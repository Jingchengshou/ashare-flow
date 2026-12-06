"""Compare isolated feature blocks or learning objectives with matched round-four books."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from .backtest import quote_days, simulate
from .buffer_study import execution_stats, verify_book
from .config import Config
from .diagnostics import block_interval, compare_curves
from .extension import extend_panel
from .factor_blocks import BLOCKS, add_blocks
from .features import build_features
from .history import load_study
from .model import label_panel, walk_forward
from .objectives import OBJECTIVES, rank_ensemble
from .policies import FIXED, historical_fees
from .ranking_metrics import weekly_ranking
from .regime_study import ARMS, load_scores

MODES = {"base": 1, "double_slippage": 2}


def weekly_metrics(scores, frame, k):
    """Only evaluate complete, mature signal cross-sections, before portfolio buffering."""
    sample = scores.merge(
        frame[["date", "symbol", "target", "label_end"]],
        on=["date", "symbol"],
        how="left",
        validate="1:1",
    )
    rows = []
    for day, group in sample.groupby("date"):
        if (
            group.label_end.isna().any()
            or group.label_end.max() > frame.date.max()
            or group.target.isna().any()
        ):
            continue
        if len(group) < k or group.score.nunique() < 2 or group.target.nunique() < 2:
            raise ValueError("Cannot compare incomplete or constant ranks")
        ranked = group.sort_values(["score", "symbol"], ascending=[False, True])
        top = ranked.target.iloc[:k]
        rows.append(
            (
                day,
                group.score.rank().corr(group.target.rank()),
                (group.score.gt(0) == group.target.gt(0)).mean(),
                top.gt(0).mean(),
                top.mean(),
            )
        )
    if not rows:
        raise ValueError("No complete forecast weeks")
    return pd.DataFrame(
        rows, columns=["date", "rank_ic", "direction_accuracy", "top_hit", "top_excess"]
    ).set_index("date")


def prediction_report(weekly, control, seed):
    if not weekly.index.equals(control.index):
        raise ValueError("Unmatched forecast weeks")
    stats = weekly.mean().to_dict()
    stats["weeks"] = len(weekly)
    diff = (weekly.rank_ic - control.rank_ic).dropna()
    stats["ic_delta"] = float(diff.mean()) if len(diff) else None
    stats["ic_delta_ci"] = (
        block_interval(diff.to_numpy(), seed, block=4).tolist() if len(diff) >= 8 else None
    )
    if "ndcg_at_k" in weekly:
        stats["ic_weeks"] = int(weekly.rank_ic.count())
        if not stats["ic_weeks"]:
            stats["rank_ic"] = None
        gap = weekly.top_excess - control.top_excess
        stats["top_excess_delta"] = float(gap.mean())
        stats["top_excess_delta_ci"] = (
            block_interval(gap.to_numpy(), seed, block=4).tolist() if len(gap) >= 8 else None
        )
    return stats


def forecasts(frame, cfg, with_flow, start, objectives):
    """Refit each variant independently. M4 combines only the four matched score tables."""
    if objectives:
        fitted = {}
        for name in OBJECTIVES:
            scores = walk_forward(frame, cfg, with_flow, objective=name)
            fitted[name] = scores.loc[scores.date >= start].reset_index(drop=True)
            yield name, fitted[name]
        yield "M4", rank_ensemble(fitted)
    else:
        for name in ["F0", *BLOCKS]:
            if name == "F1" and not with_flow:
                continue
            scores = walk_forward(frame, cfg, with_flow, block=name)
            yield name, scores.loc[scores.date >= start].reset_index(drop=True)


def run_arm(
    panel, frame, prepared, cfg, arm, window, prior, baseline, previous, out, *, objectives=False
):
    history = previous / window / arm
    ref = prior[window][arm]
    frozen = load_scores((baseline / arm if window == "original" else history) / "scores.csv", ref)
    stream = forecasts(frame, cfg, arm == "price_flow", pd.Timestamp(ref["start"]), objectives)
    return evaluate_forecasts(
        panel,
        frame,
        prepared,
        cfg,
        arm,
        window,
        out,
        stream,
        control_name="M0" if objectives else "F0",
        metric_fn=weekly_ranking if objectives else weekly_metrics,
        blocks=None if objectives else BLOCKS,
        frozen=frozen,
        history=history,
    )


def evaluate_forecasts(
    panel,
    frame,
    prepared,
    cfg,
    arm,
    window,
    out,
    stream,
    *,
    control_name,
    metric_fn,
    blocks,
    frozen=None,
    history=None,
):
    """Replay a control-first stream. New periods may have no archived control."""
    if (frozen is None) != (history is None):
        raise ValueError("Supply both archived forecasts and books or neither")
    rule = ARMS[arm]
    navs = {mode: {} for mode in MODES}
    variants = {}
    result = {"rule": rule, "baseline_verified": frozen is not None}
    result["models" if blocks is None else "blocks"] = variants
    for name, scores in stream:
        if name in variants or (not variants and name != control_name):
            raise ValueError("Expected unique variants starting with the control")
        if name == control_name:
            result["signal_weeks"] = scores.date.nunique()
            if frozen is None:
                frozen = scores
        print(window, arm, name, flush=True)
        keys = ["date", "symbol", "trained_through"]
        if not scores[keys].equals(frozen[keys]) or (scores.trained_through > scores.date).any():
            raise ValueError("Candidate set or training cutoff changed")
        if name == control_name and not scores.equals(frozen):
            raise ValueError("Control predictions differ from round four")
        folder = out / window / arm / name
        folder.mkdir(parents=True)
        file = folder / "scores.csv"
        scores.to_csv(file, index=False)
        weekly = metric_fn(scores, frame, cfg.top_k)
        weekly.to_csv(folder / "weekly.csv")
        if name == control_name:
            control = weekly
        entry = {
            "score_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "prediction": prediction_report(weekly, control, cfg.seed),
        }
        if blocks is not None:
            cols = blocks.get(name, [])
            observed = frame.set_index(["date", "symbol"])[cols].reindex(
                pd.MultiIndex.from_frame(scores[["date", "symbol"]])
            )
            entry["coverage"] = observed.notna().mean().to_dict()
        for mode, mult in MODES.items():
            params = replace(cfg, slippage_bps=cfg.slippage_bps * mult)
            daily, orders = simulate(
                panel,
                scores,
                params,
                hold_rank=FIXED[rule],
                prepared_days=prepared,
                fee_schedule=historical_fees,
            )
            if name == control_name and history is not None:
                verify_book(history / mode / rule, daily, orders)
            dest = folder / mode
            dest.mkdir()
            daily.to_csv(dest / "daily.csv", index=False)
            orders.to_csv(dest / "orders.csv", index=False)
            entry[mode] = execution_stats(daily, orders, panel)
            navs[mode][name] = daily.set_index("date").equity / cfg.initial_cash
        variants[name] = entry

    for mode, curves in navs.items():
        nav = pd.DataFrame(curves)
        nav.to_csv(out / window / arm / f"{mode}_curves.csv", index_label="date")
        comparisons = {}
        for name in nav.columns[1:]:
            comparison = compare_curves(
                nav[[control_name, name]], seed=cfg.seed, pair=(control_name, name)
            )
            comparisons[name] = comparison["increment"]
            for block, metrics in comparison["metrics"].items():
                variants[block][mode].update(metrics)
        result[mode + "_increment"] = comparisons
    return result


def run_window(panel, index, window, prior, baseline, previous, out, *, objectives=False):
    cfg = Config(**prior["config"])
    if cfg != Config():
        raise ValueError("Expected round-four research settings")
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    market = index.reindex(dates)
    features = build_features(panel)
    if market.isna().any() or not (market > 0).all():
        raise ValueError("Invalid benchmark coverage")
    if not objectives:
        features = add_blocks(features, market)
    frame = label_panel(features, cfg.horizon)
    ref = prior[window]["price"]
    start = pd.Timestamp(ref["start"])
    if dates[-1] != pd.Timestamp(ref["end"]):
        raise ValueError("Unexpected final date")
    prepared = tuple(quote_days(panel.loc[panel.date >= start]))
    report = {
        "start": ref["start"],
        "end": ref["end"],
        "index_return": float(market.iloc[-1] / market.at[start] - 1),
        "arms": {},
    }
    for arm in ARMS:
        if arm == "price_flow" and window == "later":
            continue
        report["arms"][arm] = run_arm(
            panel,
            frame,
            prepared,
            cfg,
            arm,
            window,
            prior,
            baseline,
            previous,
            out,
            objectives=objectives,
        )
    return report


def screen(report, *, objectives=False):
    """Apply the pre-specified joint checks only to the two complete B2 windows."""
    checks = {}
    control_name = "M0" if objectives else "F0"
    criteria = ("top_excess", "ndcg_at_k") if objectives else ("rank_ic", "top_hit")
    candidates = [*OBJECTIVES[1:], "M4"] if objectives else list(BLOCKS)
    for name in candidates:
        by_window = {}
        for window in ("earlier", "original"):
            section = report[window]["arms"]["price_flow"]["models" if objectives else "blocks"]
            variant, control = section[name], section[control_name]
            conditions = {
                key: variant["prediction"][key] > control["prediction"][key] for key in criteria
            }
            for mode in MODES:
                conditions[mode + "_net"] = (
                    variant[mode]["net_return"] > control[mode]["net_return"]
                )
                conditions[mode + "_risk"] = variant[mode]["max_drawdown"] < 0.30
            by_window[window] = conditions
        checks[name] = {
            "criteria": by_window,
            "retain": all(all(x.values()) for x in by_window.values()),
        }
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "earlier", "qlib", "benchmark", "baseline", "previous", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument(
        "--objectives", action="store_true", help="Run M0–M4 with the original features"
    )
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError("Choose a new or empty output path")
    prior = json.loads((args.previous / "comparison.json").read_text(encoding="utf8"))
    index = pd.read_csv(args.benchmark, parse_dates=["date"]).set_index("date").close
    report = {"config": asdict(Config())}
    if args.objectives:
        report.update(features="F0", primary_pair=["M0", "M2"])
    else:
        report["features"] = BLOCKS
    panel, audit = load_study(args.data, args.qlib)
    for window in ("original", "later", "earlier"):
        if window == "later":
            panel, audit = extend_panel(panel, args.qlib)
        elif window == "earlier":
            panel, audit = load_study(args.earlier, args.qlib, start=20210104, end=20221230)
        if audit != prior["audit"][window]:
            raise ValueError(f"Input coverage changed for {window}")
        report[window] = run_window(
            panel,
            index,
            window,
            prior,
            args.baseline,
            args.previous,
            args.out,
            objectives=args.objectives,
        )
    report["screen"] = screen(report, objectives=args.objectives)
    payload = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "comparison.json").write_text(payload + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
