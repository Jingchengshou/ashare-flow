"""Replay archived forecasts without calling a training routine (rounds 11–14)."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from .backtest import quote_days, simulate
from .buffer_study import execution_stats, verify_book
from .config import Config
from .diagnostics import compare_curves
from .extension import extend_panel
from .history import load_study
from .industry_caps import Allocation
from .industry_weights import benchmark_weights
from .policies import FIXED, historical_fees
from .regime_study import ARMS, load_scores
from .signal_horizon import horizon_report

MODES = {"base": 1, "double_slippage": 2}
FULL = ("holdout", "earlier", "original")
CANDIDATES = ("C30", "C20", "C15", "CR", "R20", "W1", "W2")


def cadence(scores, name):
    """Anchor both phases to the same ordered weekly signal calendar."""
    if name not in ("W1", "W2"):
        return scores
    dates = pd.DatetimeIndex(scores.date.unique()).sort_values()
    return scores.loc[scores.date.isin(dates[int(name == "W2") :: 2])]


def align_cash(daily, dates, cash):
    """Include all-cash days before the second phase first generates a signal."""
    observed = pd.DatetimeIndex(daily.date)
    if not len(observed) or not dates[-len(observed) :].equals(observed):
        raise ValueError("Missing or misaligned daily valuations")
    if len(observed) == len(dates):
        return daily
    initial = pd.DataFrame(
        {
            "date": dates[: -len(observed)],
            "equity": float(cash),
            "cash": float(cash),
            "exposure": 0.0,
            "drawdown": 0.0,
            "cap": 1.0,
            "halted": False,
        }
    )
    return pd.concat([initial, daily], ignore_index=True)


def replay(panel, prepared, scores, cfg, rank, benchmark, source, out, mode):
    dates = pd.DatetimeIndex([day for day, _ in prepared])
    curves, stats = {}, {}
    names = ["C0", "C30", "C20", "C15"]
    if benchmark is not None:
        names.append("CR")
    names.extend(["Q20", "R20", "W1", "W2"])
    if mode == "base":
        names.append("free")
    budget = None
    for name in names:
        folder = out / mode / name
        folder.mkdir(parents=True)
        alloc = Allocation(name, benchmark=benchmark, matched=budget)
        params = cfg
        if name == "free":
            params = replace(
                cfg, slippage_bps=0, commission=0, min_commission=0, transfer_fee=0, stamp_tax=0
            )
        daily, orders = simulate(
            panel,
            cadence(scores, name),
            params,
            hold_rank=rank,
            prepared_days=prepared,
            fee_schedule=None if name == "free" else historical_fees,
            allocation=alloc,
            observe_close=alloc.observe,
        )
        idle = len(dates) - len(daily)
        daily = align_cash(daily, dates, cfg.initial_cash)
        if idle:
            alloc.closes[:0] = [(day, 0.0, 0.0) for day in dates[:idle]]
        if name == "C0":
            verify_book(source / mode, daily, orders)
        if name == "C20":
            budget = alloc.gross
        daily.to_csv(folder / "daily.csv", index=False)
        orders.to_csv(folder / "orders.csv", index=False)
        stats[name] = {**execution_stats(daily, orders, panel), **alloc.report(folder)}
        if name == "Q20":
            gap = pd.Series(alloc.gross) - pd.Series(budget)
            if gap.isna().any() or gap.max() > 1e-10:
                raise ValueError("Matched gross budget exceeded or misaligned")
            stats[name]["lower_budget_weeks"] = int(gap.lt(-1e-10).sum())
            stats[name]["mean_target_gap"] = float(gap.mean())
        curves[name] = daily.set_index("date").equity / cfg.initial_cash
    nav = pd.DataFrame(curves)
    nav.to_csv(out / mode / "curves.csv", index_label="date")
    inc = {}
    for ref, name in [("C0", n) for n in names[1:]] + [("Q20", "C20"), ("C20", "R20")]:
        delta = compare_curves(nav[[ref, name]], pair=(ref, name), seed=cfg.seed)
        inc[f"{name}-{ref}"] = delta["increment"]
        for k, m in delta["metrics"].items():
            stats[k].update(m)
    return {"rules": stats, "increments": inc}


def run_window(panel, window, prior, archive, root, qlib, out):
    cfg = Config(**prior["config"])
    if cfg != Config():
        raise ValueError("Unexpected reference configuration")
    reference = prior[window]
    start = pd.Timestamp(reference["start"])
    prepared = tuple(quote_days(panel.loc[panel.date >= start]))
    if prepared[-1][0] != pd.Timestamp(reference["end"]):
        raise ValueError("Unexpected final date")
    result = {k: reference[k] for k in ("start", "end", "index_return")}
    result["arms"] = {}
    schedule = benchmark = None
    for arm, section in reference["arms"].items():
        source = archive / window / arm / "S0"
        info = {
            **section["blocks"]["S0"],
            "signal_weeks": section["signal_weeks"],
            "start": reference["start"],
        }
        scores = load_scores(source / "scores.csv", info)
        days = pd.DatetimeIndex(scores.date.unique())
        if schedule is None:
            schedule = days
            if window != "later":
                benchmark = benchmark_weights(root, qlib, days)
                result["mean_unknown_index_weight"] = sum(
                    s.get("unknown", 0.0) for s in benchmark.values()
                ) / len(days)
        if not days.equals(schedule) or section["rule"] != ARMS[arm]:
            raise ValueError("Inconsistent signal schedule or holding rule")
        dest = out / window / arm
        dest.mkdir(parents=True)
        weekly, metrics = horizon_report(panel, scores, cfg)
        weekly.to_csv(dest / "horizons.csv")
        study = {"score_sha256": info["score_sha256"], "rule": section["rule"], "horizons": metrics}
        for mode, mult in MODES.items():
            print(window, arm, mode, flush=True)
            params = replace(cfg, slippage_bps=cfg.slippage_bps * mult)
            study[mode] = replay(
                panel,
                prepared,
                scores,
                params,
                FIXED[section["rule"]],
                benchmark,
                source,
                dest,
                mode,
            )
        result["arms"][arm] = study
    return result


def screen(report):
    checks = {}
    for name in CANDIDATES:
        tests = {}
        for w in FULL:
            for mode in MODES:
                book = report[w]["arms"]["price_flow"][mode]["rules"]
                row = book[name]
                checks_here = {
                    "net": row["net_return"] > book["C0"]["net_return"],
                    "risk": row["max_drawdown"] < 0.30,
                }
                if name == "C20":
                    checks_here["matched"] = row["net_return"] > book["Q20"]["net_return"]
                tests[w + "_" + mode] = checks_here
        checks[name] = {"criteria": tests, "pass": all(all(t.values()) for t in tests.values())}
    checks["fortnightly"] = {"pass": checks["W1"]["pass"] and checks["W2"]["pass"]}
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "earlier", "holdout", "previous", "out", "qlib"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--reserve", type=Path, help="Audit only, never fit or score this history")
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError("Choose a new or empty output path")
    prior = json.loads((args.previous / "comparison.json").read_text(encoding="utf8"))
    report = {"config": asdict(Config()), "primary": "C20", "reference": "C0"}
    panel, audit = load_study(args.data, args.qlib)
    for window in ("original", "later", "earlier", "holdout"):
        root = args.data
        if window == "later":
            panel, audit = extend_panel(panel, args.qlib)
        elif window == "earlier":
            root = args.earlier
            panel, audit = load_study(root, args.qlib, start=20210104, end=20221230)
        elif window == "holdout":
            root = args.holdout
            panel, audit = load_study(root, args.qlib, start=20190102, end=20201231)
        if audit != prior["audit"][window]:
            raise ValueError(f"History changed for {window}")
        report[window] = run_window(panel, window, prior, args.previous, root, args.qlib, args.out)
    report["screen"] = screen(report)
    if args.reserve:
        _, report["reserve_audit"] = load_study(
            args.reserve, args.qlib, start=20160201, end=20181228
        )
    (args.out / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
