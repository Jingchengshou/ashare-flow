"""Compare B0–B5 on matched scores, including a separate price-only continuation."""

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
from .features import build_features
from .history import load_study
from .model import label_panel, walk_forward
from .policies import FIXED, POLICIES, Replacement, historical_fees, volatility_ranks

START = {"earlier": "2021-09-01", "original": "2023-09-01", "later": "2026-06-12"}


def scenario(panel, scores, cfg, index, ranks, prepared, out, books=None):
    nav, stats, decisions = {}, {}, {}
    by_date = {date: g.set_index("symbol").score.to_dict() for date, g in scores.groupby("date")}
    for name in POLICIES:
        policy = None if name in FIXED else Replacement(name, ranks, by_date)
        daily, orders = simulate(
            panel,
            scores,
            cfg,
            hold_rank=FIXED.get(name),
            policy=policy,
            prepared_days=prepared,
            fee_schedule=historical_fees,
        )
        if books and name in books:
            verify_book(books[name], daily, orders)
        target = out / name
        target.mkdir(parents=True)
        daily.to_csv(target / "daily.csv", index=False)
        orders.to_csv(target / "orders.csv", index=False)
        nav[name] = daily.set_index("date").equity / cfg.initial_cash
        stats[name] = execution_stats(daily, orders, panel)
        if policy:
            events = pd.DataFrame(policy.events)
            events.to_csv(target / "decisions.csv", index=False)
            if name == "B4":
                decisions["weeks_by_rank"] = {
                    str(rank): int(n) for rank, n in events.hold_rank.value_counts().items()
                }
            else:
                valid = events.threshold_bps.dropna()
                decisions["switches_approved"] = int(events.approved.sum())
                decisions["threshold_bps_range"] = (
                    [float(valid.min()), float(valid.max())] if len(valid) else []
                )

    curves = pd.DataFrame(nav)
    matched = index.loc[curves.index]
    curves["csi300"] = matched / matched.iloc[0]
    result = compare_curves(curves, seed=cfg.seed, pair=("B1", "B5"))
    for name, trade in stats.items():
        m = result["metrics"][name]
        m.update(trade)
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
    result.update(decisions=decisions, slippage_bps=cfg.slippage_bps)
    curves.to_csv(out / "curves.csv", index_label="date")
    return result


def run_window(panel, index, cfg, out, window, baseline=None, buffer=None):
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    ranks = volatility_ranks(index.reindex(dates))
    start = pd.Timestamp(START[window])
    prepared = tuple(quote_days(panel.loc[panel.date >= start]))
    frame = None if window == "original" else label_panel(build_features(panel), cfg.horizon)
    arms = ["price"] if window == "later" else ["price", "price_flow"]
    match = None
    report = {}
    for arm in arms:
        print(window, arm, flush=True)
        target = out / window / arm
        target.mkdir(parents=True)
        books = None
        if window == "original":
            books = {"B0": baseline / arm, "B1": buffer / arm}
            source = baseline / arm / "scores.csv"
            scores = read_book(source, scores=True)
        else:
            scores = walk_forward(frame, cfg, with_flow=arm == "price_flow")
            scores = scores.loc[scores.date >= start].reset_index(drop=True)
            source = target / "scores.csv"
            scores.to_csv(source, index=False)
        if (
            scores.empty
            or scores.date.min() < start
            or scores.groupby("date").size().min() <= cfg.top_k
        ):
            raise ValueError("Invalid prediction coverage")
        if scores.trained_through.isna().any() or (scores.trained_through > scores.date).any():
            raise ValueError("Unmatured training label")
        keys = scores[["date", "symbol", "trained_through"]]
        if match is not None and not keys.equals(match):
            raise ValueError("Different model calendars or pools")
        match = keys
        section = {
            "start": str(scores.date.min().date()),
            "end": str(dates[-1].date()),
            "signal_weeks": int(scores.date.nunique()),
            "score_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "verified_books": list(books or {}),
        }
        for label, multiplier in [("base", 1), ("double_slippage", 2)]:
            params = replace(cfg, slippage_bps=cfg.slippage_bps * multiplier)
            section[label] = scenario(
                panel,
                scores,
                params,
                index,
                ranks,
                prepared,
                target / label,
                books if multiplier == 1 else None,
            )
        report[arm] = section
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "earlier", "qlib", "benchmark", "baseline", "buffer", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError("Choose a new or empty output path")
    cfg = Config(**json.loads((args.baseline / "study.json").read_text())["config"])
    if cfg != Config():
        raise ValueError("This protocol requires the original research configuration")
    index = pd.read_csv(args.benchmark, parse_dates=["date"]).set_index("date").close
    audit = {}
    report = {"config": asdict(cfg), "audit": audit, "increment_pair": ["B1", "B5"]}
    panel, audit["original"] = load_study(args.data, args.qlib)
    report["original"] = run_window(
        panel, index, cfg, args.out, "original", args.baseline, args.buffer
    )
    extended, audit["later"] = extend_panel(panel, args.qlib)
    report["later"] = run_window(extended, index, cfg, args.out, "later")
    early, audit["earlier"] = load_study(args.earlier, args.qlib, start=20210104, end=20221230)
    report["earlier"] = run_window(early, index, cfg, args.out, "earlier")
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
