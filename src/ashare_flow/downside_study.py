"""Frozen return forecasts plus a separately fitted bottom-decile classifier."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from .backtest import quote_days, simulate
from .buffer_study import execution_stats, verify_book
from .config import Config
from .diagnostics import compare_curves
from .downside import PENALTY, RULES, EntryPolicy, add_risk, high_risk
from .downside_metrics import weekly_downside
from .extension import extend_panel
from .features import build_features
from .history import load_study
from .model import label_panel
from .policies import FIXED, historical_fees
from .regime_study import ARMS, load_scores

MODES = {"base": 1, "double_slippage": 2}
POOL = ["risk_auc", "brier", "brier_null", "high_risk_hit", "low_risk_hit"]
QUALITY = ["bottom_rate", "top_rate", "mean_excess", "negative_excess"]


def entry_stats(weekly):
    n = int(weekly.entries.sum())
    if not n:
        raise ValueError("No mature entry decisions")
    return {
        "entries": n,
        **(weekly[QUALITY].mul(weekly.entries, axis=0).sum() / n).to_dict(),
    }


def replay(panel, frame, prepared, cfg, scores, rule, history, out, mode):
    high = high_risk(scores)
    adjusted = scores.assign(score=scores.score - PENALTY * scores.risk)
    nav, stats, quotas = {}, {}, {}
    for name in RULES:
        folder = out / name / mode
        folder.mkdir(parents=True)
        policy = EntryPolicy(name, FIXED[rule], high, quotas if name == "D4" else None)
        daily, orders = simulate(
            panel,
            adjusted if name in ("D2", "D3") else scores,
            cfg,
            policy=policy,
            prepared_days=prepared,
            fee_schedule=historical_fees,
        )
        if name == "D0":
            verify_book(history / mode / rule, daily, orders)
        daily.to_csv(folder / "daily.csv", index=False)
        orders.to_csv(folder / "orders.csv", index=False)
        policy.log().to_csv(folder / "proposals.csv", index=False)
        nav[name] = daily.set_index("date").equity / cfg.initial_cash
        week = weekly_downside(scores, frame, policy.entries)
        week.to_csv(folder / "weekly.csv")
        stats[name] = {
            **execution_stats(daily, orders, panel),
            "quality": entry_stats(week),
            "proposed": sum(map(len, policy.proposed.values())),
            "planned": sum(map(len, policy.entries.values())),
        }
        if name == "D0":
            diagnostics = {"weeks": len(week), **week[POOL].mean().to_dict()}
        if name == "D1":
            quotas = {d: len(names) for d, names in policy.entries.items()}
            matched = weekly_downside(scores, frame, policy.matched)
            if not matched.entries.equals(week.entries):
                raise ValueError("Unequal entry counts in paired prediction control")
            matched.to_csv(folder / "matched.csv")
            stats[name]["matched"] = entry_stats(matched)
            stats[name]["changed"] = sum(
                len(set(names) - set(policy.matched[d]))
                for d, names in policy.entries.items()
                if d in week.index
            )
        if name == "D4":
            gaps = [quotas[d] - len(v) for d, v in policy.entries.items()]
            stats[name].update(shortfall=sum(gaps), shortfall_weeks=sum(x > 0 for x in gaps))
    curves = pd.DataFrame(nav)
    curves.to_csv(out / f"{mode}_curves.csv", index_label="date")
    increments = {}
    for ref, name in [("D0", k) for k in RULES[1:]] + [("D4", "D1")]:
        result = compare_curves(curves[[ref, name]], seed=cfg.seed, pair=(ref, name))
        increments[f"{name}-{ref}"] = result["increment"]
        for key, metrics in result["metrics"].items():
            stats[key].update(metrics)
    return {"rules": stats, "increments": increments, "classifier": diagnostics}


def run_window(panel, index, window, prior, baseline, previous, out):
    cfg = Config(**prior["config"])
    if cfg != Config():
        raise ValueError("Unexpected round-four settings")
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    market = index.reindex(dates)
    ref = prior[window]["price"]
    start = pd.Timestamp(ref["start"])
    if dates[-1] != pd.Timestamp(ref["end"]) or not market.gt(0).all():
        raise ValueError("Invalid benchmark or history coverage")
    frame = label_panel(build_features(panel), cfg.horizon)
    prepared = tuple(quote_days(panel.loc[panel.date >= start]))
    result = {
        "start": ref["start"],
        "end": ref["end"],
        "index_return": float(market.iloc[-1] / market.at[start] - 1),
        "arms": {},
    }
    for arm, rule in ARMS.items():
        if window == "later" and arm == "price_flow":
            continue
        history = previous / window / arm
        source = baseline / arm if window == "original" else history
        frozen = load_scores(source / "scores.csv", prior[window][arm])
        scores = add_risk(frozen, frame, cfg, arm == "price_flow")
        folder = out / window / arm
        folder.mkdir(parents=True)
        file = folder / "scores.csv"
        scores.to_csv(file, index=False)
        section = {
            "score_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "rule": rule,
            "signal_weeks": scores.date.nunique(),
        }
        for mode, mult in MODES.items():
            print(window, arm, mode, flush=True)
            settings = replace(cfg, slippage_bps=cfg.slippage_bps * mult)
            section[mode] = replay(
                panel, frame, prepared, settings, scores, rule, history, folder, mode
            )
        result["arms"][arm] = section
    return result


def screen(report):
    checks = {}
    for key in ("D1", "D2", "D3"):
        by_window = {}
        for window in ("earlier", "original"):
            arm = report[window]["arms"]["price_flow"]
            base = arm["base"]["rules"]
            q = base[key]["quality"]
            refs = {"D0": base["D0"]["quality"]}
            if key == "D1":
                refs["matched"] = base[key]["matched"]
            conditions = {}
            for label, other in refs.items():
                conditions[label + "_bottom"] = q["bottom_rate"] < other["bottom_rate"]
                conditions[label + "_excess"] = q["mean_excess"] > other["mean_excess"]
            for mode in MODES:
                rules = arm[mode]["rules"]
                candidate = rules[key]
                conditions[mode + "_net"] = candidate["net_return"] > rules["D0"]["net_return"]
                conditions[mode + "_risk"] = candidate["max_drawdown"] < 0.30
                if key == "D1":
                    conditions[mode + "_quota"] = (
                        candidate["net_return"] > rules["D4"]["net_return"]
                    )
            by_window[window] = conditions
        checks[key] = {
            "criteria": by_window,
            "retain": all(all(c.values()) for c in by_window.values()),
        }
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "earlier", "qlib", "benchmark", "baseline", "previous", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError("Choose a new or empty output path")
    prior = json.loads((args.previous / "comparison.json").read_text(encoding="utf8"))
    index = pd.read_csv(args.benchmark, parse_dates=["date"]).set_index("date").close
    report = {"config": asdict(Config()), "penalty": PENALTY, "primary_pair": ["D0", "D1"]}
    panel, audit = load_study(args.data, args.qlib)
    for window in ("original", "later", "earlier"):
        if window == "later":
            panel, audit = extend_panel(panel, args.qlib)
        elif window == "earlier":
            panel, audit = load_study(args.earlier, args.qlib, start=20210104, end=20221230)
        if audit != prior["audit"][window]:
            raise ValueError(f"Input coverage changed for {window}")
        report[window] = run_window(
            panel, index, window, prior, args.baseline, args.previous, args.out
        )
    report["screen"] = screen(report)
    (args.out / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
