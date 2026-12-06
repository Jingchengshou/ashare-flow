"""Reproduce the first matched historical experiment from local archives."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

from .backtest import simulate
from .cli import evaluate
from .config import Config
from .diagnostics import compare_curves, pool_benchmark
from .features import build_features
from .history import load_study
from .model import label_panel, walk_forward


def delay(scores, calendar):
    """Defer execution by one session without reselecting at the later close."""
    postponed = scores.copy()
    idx = calendar.get_indexer(scores.date)
    if (idx < 0).any() or (idx + 1 >= len(calendar)).any():
        raise ValueError("No next session for deferred signal")
    postponed["date"] = calendar[idx + 1]
    return postponed


def study(panel, index, cfg, out, audit, *, start="2023-09-01"):
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose a new or empty output path")
    frame = label_panel(build_features(panel), cfg.horizon)
    calendar = pd.DatetimeIndex(panel.date.unique()).sort_values()
    results = {"config": asdict(cfg), "audit": audit, "arms": {}, "stress": {}}
    curves = {}
    match = None
    for name, flow in [("price", False), ("price_flow", True)]:
        scores = walk_forward(frame, cfg, with_flow=flow)
        scores = scores.loc[scores.date >= pd.Timestamp(start)].reset_index(drop=True)
        if scores.empty or scores.groupby("date").size().min() <= cfg.top_k:
            raise ValueError("Not enough candidates for a selection study")
        keys = scores[["date", "symbol", "trained_through"]]
        if match is None:
            match = keys
        elif not keys.equals(match):
            raise ValueError("Scoring dates or candidate pools differ between arms")
        target = out / name
        target.mkdir(parents=True)
        daily, orders = simulate(panel, scores, cfg)
        summary, ic = evaluate(scores, frame, daily, orders, cfg)
        summary["mean_exposure"] = float(daily.exposure.mean())
        summary["paused_from"] = (
            str(daily.loc[daily.halted, "date"].iloc[0].date()) if daily.halted.any() else None
        )
        results["arms"][name] = summary
        curves[name] = daily.set_index("date").equity / cfg.initial_cash
        for stem, data in {"scores": scores, "ic": ic, "orders": orders, "daily": daily}.items():
            data.to_csv(target / f"{stem}.csv", index=False)
        for scenario, orders_at, settings in [
            ("double_slippage", scores, replace(cfg, slippage_bps=2 * cfg.slippage_bps)),
            ("extra_session", delay(scores, calendar), cfg),
            (
                "zero_cost",
                scores,
                replace(
                    cfg, slippage_bps=0, commission=0, min_commission=0, transfer_fee=0, stamp_tax=0
                ),
            ),
        ]:
            # Keep the original dated list. An execution halt is tested on the fill date.
            stressed, _ = simulate(panel, orders_at, settings, check_eligibility=False)
            results["stress"].setdefault(scenario, {})[name] = {
                "net_return": float(stressed.equity.iloc[-1] / cfg.initial_cash - 1),
                "max_drawdown": float(stressed.drawdown.max()),
                "risk_halted": bool(stressed.halted.any()),
            }
    curves["pool_equal"] = pool_benchmark(panel, scores)
    aligned = index.reindex(curves["price"].index)
    curves["csi300"] = aligned / aligned.iloc[0]
    nav = pd.DataFrame(curves)
    results.update(compare_curves(nav, seed=cfg.seed))
    nav.to_csv(out / "curves.csv", index_label="date")
    (out / "study.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "qlib", "benchmark", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    cfg = Config.load(args.config)
    panel, audit = load_study(args.data, args.qlib)
    index = pd.read_csv(args.benchmark, parse_dates=["date"]).set_index("date").close
    result = study(panel, index, cfg, args.out, audit)
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
