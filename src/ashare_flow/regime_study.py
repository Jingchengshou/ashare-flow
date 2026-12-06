"""Replay fourth-round forecasts with market-state and constant exposure limits."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from .backtest import quote_days, simulate
from .buffer_study import execution_stats, read_book, verify_book
from .config import Config
from .diagnostics import compare_curves
from .extension import extend_panel
from .history import load_study
from .policies import FIXED, historical_fees
from .regimes import CAPS, market_states
from .restoration import matched_weeks, rebound_gate

ARMS = {"price": "B1", "price_flow": "B2"}


def load_scores(path, reference):
    """Fail before replay if predictions or point-in-time training dates changed."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference["score_sha256"]:
        raise ValueError(f"Prediction checksum differs from round four: {path}")
    scores = read_book(path, scores=True)
    if (
        scores.empty
        or scores.date.isna().any()
        or scores.trained_through.isna().any()
        or (scores.trained_through > scores.date).any()
        or scores.date.min() != pd.Timestamp(reference["start"])
        or scores.date.nunique() != reference["signal_weeks"]
    ):
        raise ValueError("Invalid training dates or signal coverage")
    return scores


def attribution(curves, pair=("R0", "R1")):
    """Split the arithmetic daily return gap by realized index direction, ex post."""
    returns = curves.pct_change(fill_method=None).iloc[1:]
    gap = returns[pair[1]] - returns[pair[0]]
    return {
        label: {"days": int(mask.sum()), "sum_daily_gap": float(gap[mask].sum())}
        for label, mask in [
            ("up", returns.csi300 > 0),
            ("down", returns.csi300 < 0),
            ("flat", returns.csi300 == 0),
        ]
    }


def replay(panel, scores, cfg, index, states, prepared, source, out, rank, *, restore_from=None):
    limits = {
        "R0": None,
        "R1": states.market_cap,
        "R2": pd.Series(0.60, index=states.index),
        "R3": states.market_cap.shift(1),
    }
    gates = {}
    if restore_from is not None:
        gates = {
            "D1": pd.Series(True, index=states.index),
            "D2": rebound_gate(index, states.market_cap),
        }
        limits = {
            "R0": None,
            "R1": states.market_cap,
            "D1": states.market_cap,
            "D2": states.market_cap,
        }
    curves, trading = {}, {}
    for name, series in limits.items():
        daily, orders = simulate(
            panel,
            scores,
            cfg,
            hold_rank=rank,
            prepared_days=prepared,
            fee_schedule=historical_fees,
            market_caps=series,
            restore_on=gates.get(name),
        )
        if name == "R0":
            verify_book(source, daily, orders)
        if restore_from is not None and name in ("R0", "R1"):
            verify_book(restore_from / name, daily, orders)
        target = out / name
        target.mkdir(parents=True)
        daily.to_csv(target / "daily.csv", index=False)
        orders.to_csv(target / "orders.csv", index=False)
        curves[name] = daily.set_index("date").equity / cfg.initial_cash
        trading[name] = execution_stats(daily, orders, panel)
        if name in gates:
            trading[name]["restoration"] = matched_weeks(
                panel, scores, cfg, prepared, rank, series, gates[name], daily, orders, target
            )
    nav = pd.DataFrame(curves)
    benchmark = index.loc[nav.index]
    nav["csi300"] = benchmark / benchmark.iloc[0]
    nav.to_csv(out / "curves.csv", index_label="date")
    pair = ("R1", "D1") if gates else ("R0", "R1")
    result = compare_curves(nav, seed=cfg.seed, pair=pair)
    if gates:
        result["rebound_increment"] = compare_curves(
            nav[["R1", "D2"]], seed=cfg.seed, pair=("R1", "D2")
        )["increment"]
    else:
        result["vs_fixed"] = compare_curves(nav[["R2", "R1"]], seed=cfg.seed, pair=("R2", "R1"))[
            "increment"
        ]
    result["direction"] = attribution(nav, pair)
    result["slippage_bps"] = cfg.slippage_bps
    result["verified_book"] = True
    for name, stats in trading.items():
        m = result["metrics"][name]
        m.update(stats)
        m["meets_targets"] = (
            None
            if m["annualized_return"] is None
            else (
                m["annualized_return"] > 0.20
                and m["max_drawdown"] < 0.20
                and m["sharpe_zero_rf"] is not None
                and m["sharpe_zero_rf"] > 1
            )
        )
    return result


def run_window(panel, index, prior, baseline, previous, out, window, *, restore_from=None):
    cfg = Config(**prior["config"])
    if cfg != Config():
        raise ValueError("Expected round-four research settings")
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    market = index.reindex(dates)
    states = market_states(market)
    reference = prior[window]["price"]
    start = pd.Timestamp(reference["start"])
    if (
        dates[-1] != pd.Timestamp(reference["end"])
        or states.market_cap.shift(1).loc[start:].isna().any()
    ):
        raise ValueError("Insufficient prehistory or different end date")
    prepared = tuple(quote_days(panel.loc[panel.date >= start]))
    path = out / window
    path.mkdir(parents=True)
    if restore_from is not None:
        states["rapid_rebound"] = rebound_gate(market, states.market_cap)
    states.loc[start:].to_csv(path / "states.csv", index_label="date")
    # Exclude the final close, which cannot affect any fill inside the window.
    effective = states.state.loc[start:].iloc[:-1]
    report = {
        "start": str(start.date()),
        "end": str(dates[-1].date()),
        "state_days": {name: int((effective == name).sum()) for name in CAPS},
        "state_changes": int(effective.ne(effective.shift()).iloc[1:].sum()),
        "arms": {},
    }
    for arm, rule in ARMS.items():
        if window == "later" and arm == "price_flow":
            continue
        print(window, arm, rule, flush=True)
        ref = prior[window][arm]
        if ref["start"] != reference["start"] or ref["end"] != reference["end"]:
            raise ValueError("Mismatched evaluation periods")
        root = previous / window / arm
        scores = load_scores((baseline / arm if window == "original" else root) / "scores.csv", ref)
        section = {
            "rule": rule,
            "score_sha256": ref["score_sha256"],
            "signal_weeks": ref["signal_weeks"],
        }
        for mode, mult in [("base", 1), ("double_slippage", 2)]:
            params = replace(cfg, slippage_bps=cfg.slippage_bps * mult)
            section[mode] = replay(
                panel,
                scores,
                params,
                market,
                states,
                prepared,
                root / mode / rule,
                path / arm / mode,
                FIXED[rule],
                restore_from=restore_from / window / arm / mode
                if restore_from is not None
                else None,
            )
        report["arms"][arm] = section
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "earlier", "qlib", "benchmark", "baseline", "previous", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument(
        "--restore-from", type=Path, help="Run round six against these round-five books"
    )
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError("Choose a new or empty output path")
    prior = json.loads((args.previous / "comparison.json").read_text(encoding="utf8"))
    index = pd.read_csv(args.benchmark, parse_dates=["date"]).set_index("date").close
    report = {"config": asdict(Config()), "market_caps": CAPS, "increment_pair": ["R0", "R1"]}
    if args.restore_from is not None:
        report.update(increment_pair=["R1", "D1"], rebound_pair=["R1", "D2"])
    panel, audit = load_study(args.data, args.qlib)
    for window in ["original", "later", "earlier"]:
        if window == "later":
            panel, audit = extend_panel(panel, args.qlib)
        elif window == "earlier":
            panel, audit = load_study(args.earlier, args.qlib, start=20210104, end=20221230)
        if audit != prior["audit"][window]:
            raise ValueError(f"Input coverage changed for {window}")
        report[window] = run_window(
            panel,
            index,
            prior,
            args.baseline,
            args.previous,
            args.out,
            window,
            restore_from=args.restore_from,
        )
    payload = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "comparison.json").write_text(payload + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
