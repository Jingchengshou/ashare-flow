"""Replay frozen weekly scores and compare original and buffered portfolios."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import simulate
from .config import Config
from .diagnostics import compare_curves
from .history import load_study
from .study import delay


def execution_stats(daily, orders, panel):
    """Slippage is embedded in the fill price. Never subtract it twice."""
    filled = orders.loc[orders.quantity.gt(0)].merge(
        panel[["date", "symbol", "open"]], on=["date", "symbol"], validate="1:1", how="left"
    )
    if filled.open.isna().any():
        raise ValueError("Missing open for an execution")
    cost = float(filled.fee.sum())
    slippage = float(((filled.price - filled.open).abs() * filled.quantity).sum())
    traded = float((filled.price * filled.quantity).sum())
    turnover = traded / (2 * daily.equity.mean())
    return {
        "turnover": float(turnover),
        "annualized_turnover": float(turnover * 252 / (len(daily) - 1)),
        "filled_orders": len(filled),
        "fees_cny": cost,
        "slippage_cny": slippage,
        "cost_cny": cost + slippage,
        "mean_exposure": float(daily.exposure.mean()),
        "risk_halted": bool(daily.halted.any()),
    }


def read_book(path, *, scores=False):
    return pd.read_csv(
        path,
        parse_dates=["date", "trained_through"] if scores else ["date"],
        float_precision="round_trip",
        dtype={"symbol": str},
    )


def verify_book(root, daily, orders):
    for filename, table in [("daily.csv", daily), ("orders.csv", orders)]:
        expected = read_book(root / filename)
        try:
            pd.testing.assert_frame_equal(
                expected, table, check_dtype=False, check_exact=False, rtol=1e-12, atol=1e-8
            )
        except AssertionError as exc:
            raise ValueError(f"Baseline replay differs from {root / filename}") from exc


def compare_buffer(panel, baseline: Path, out: Path, hold_rank: int = 45):
    """Take configuration and predictions from a completed stage-two study."""
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose a new or empty output path")
    prior = json.loads((baseline / "study.json").read_text(encoding="utf8"))
    cfg = Config(**prior["config"])
    days = pd.DatetimeIndex(panel.date.unique()).sort_values()
    report = {
        "config": asdict(cfg),
        "hold_rank": hold_rank,
        "arms": {},
        "csi300": prior["metrics"]["csi300"],
    }
    navs = {}
    books = {}
    reference = None
    for arm in ("price", "price_flow"):
        source = baseline / arm
        path = source / "scores.csv"
        scores = read_book(path, scores=True)
        if scores.trained_through.isna().any() or (scores.trained_through > scores.date).any():
            raise ValueError("Training label was unavailable at signal time")
        keys = scores[["date", "symbol", "trained_through"]]
        if reference is not None and not reference.equals(keys):
            raise ValueError("Model arms are not aligned")
        reference = keys
        old, old_orders = simulate(panel, scores, cfg)
        verify_book(source, old, old_orders)
        new, orders = simulate(panel, scores, cfg, hold_rank=hold_rank)
        books[arm] = (new, orders)
        nav = (
            pd.DataFrame(
                {"original": old.set_index("date").equity, "buffer": new.set_index("date").equity}
            )
            / cfg.initial_cash
        )
        navs[arm] = nav.add_prefix(f"{arm}_")
        section = compare_curves(nav, seed=cfg.seed, pair=("original", "buffer"))
        section.update(
            score_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            signal_weeks=int(scores.date.nunique()),
            replay_verified=True,
            start=str(nav.index[0].date()),
            end=str(nav.index[-1].date()),
        )
        before, after = section["metrics"].values()
        before.update(execution_stats(old, old_orders, panel))
        after.update(execution_stats(new, orders, panel))
        section["delta"] = {
            "turnover_reduction": 1 - after["turnover"] / before["turnover"]
            if before["turnover"]
            else None,
            "cost_saved_cny": before["cost_cny"] - after["cost_cny"],
            "net_return": after["net_return"] - before["net_return"],
            "max_drawdown": after["max_drawdown"] - before["max_drawdown"],
        }
        section["stress"] = {}
        for name, when, params in [
            ("double_slippage", scores, replace(cfg, slippage_bps=cfg.slippage_bps * 2)),
            ("extra_session", delay(scores, days), cfg),
            (
                "zero_cost",
                scores,
                replace(
                    cfg, slippage_bps=0, commission=0, min_commission=0, stamp_tax=0, transfer_fee=0
                ),
            ),
        ]:
            # Freeze the signal universe, including when execution is delayed.
            daily, _ = simulate(panel, when, params, check_eligibility=False, hold_rank=hold_rank)
            section["stress"][name] = {
                "original": prior["stress"][name][arm],
                "buffer": {
                    "net_return": float(daily.equity.iloc[-1] / cfg.initial_cash - 1),
                    "max_drawdown": float(daily.drawdown.max()),
                    "risk_halted": bool(daily.halted.any()),
                },
            }
        report["arms"][arm] = section
    curves = pd.concat(navs.values(), axis=1)
    if not np.isfinite(curves.to_numpy()).all():
        raise ValueError("Unaligned NAV curves")
    payload = json.dumps(report, indent=2, allow_nan=False)
    for arm, (daily, orders) in books.items():
        target = out / arm
        target.mkdir(parents=True)
        daily.to_csv(target / "daily.csv", index=False)
        orders.to_csv(target / "orders.csv", index=False)
    curves.to_csv(out / "curves.csv", index_label="date")
    (out / "comparison.json").write_text(payload + "\n", encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "qlib", "baseline", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--hold-rank", type=int, default=45)
    args = parser.parse_args()
    panel, _ = load_study(args.data, args.qlib)
    result = compare_buffer(panel, args.baseline, args.out, args.hold_rank)
    for arm, section in result["arms"].items():
        print(arm, section["delta"])


if __name__ == "__main__":
    main()
