"""Run matched price-only and price-plus-flow experiments, without a broker."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import simulate
from .config import Config
from .data import load_panel, make_demo
from .features import build_features
from .model import label_panel, walk_forward


def evaluate(scores, frame, daily, orders, cfg):
    # Join realized outcomes only after scoring and simulated execution.
    realized = scores.merge(
        frame[["date", "symbol", "target"]], on=["date", "symbol"], how="left", validate="1:1"
    ).dropna(subset=["target"])
    ic = []
    for date, group in realized.groupby("date"):
        if group.score.nunique() > 1 and group.target.nunique() > 1:
            ic.append((date, group.score.rank().corr(group.target.rank())))
    ic = pd.DataFrame(ic, columns=["date", "rank_ic"])
    pct = daily.equity.pct_change().dropna()
    growth = daily.equity.iloc[-1] / cfg.initial_cash
    summary = {
        "start": str(daily.date.iloc[0].date()),
        "end": str(daily.date.iloc[-1].date()),
        "signal_weeks": int(scores.date.nunique()),
        "ic_weeks": len(ic),
        "rank_ic": float(ic.rank_ic.mean()) if len(ic) else None,
        "net_return": float(growth - 1),
        "annualized_return": float(growth ** (252 / len(pct)) - 1) if len(pct) >= 252 else None,
        "sharpe_zero_rf": float(pct.mean() / pct.std() * np.sqrt(252)) if pct.std() > 0 else None,
        "max_drawdown": float(daily.drawdown.max()),
        "breached_limit": bool(daily.drawdown.max() >= cfg.drawdown_limit),
        "risk_halted": bool(daily.halted.any()),
        "fees_cny": float(orders.fee.sum()),
        "filled_orders": int((orders.quantity > 0).sum()),
        "blocked_orders": int(orders.status.eq("blocked").sum()),
        "one_way_turnover": float(
            (orders.quantity * orders.price).sum() / (2 * daily.equity.mean())
        ),
    }
    return summary, ic


def run_experiment(panel, cfg, out, source, *, hold_rank=None):
    frame = label_panel(build_features(panel), cfg.horizon)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"Use a new or empty output directory: {out}")
    report = {
        "source": source,
        "hold_rank": hold_rank,
        "config": asdict(cfg),
        "rows": len(frame),
        "symbols": int(frame.symbol.nunique()),
        "results": {},
    }
    tables = {}
    for name, use_flow in (("price", False), ("price_flow", True)):
        scores = walk_forward(frame, cfg, with_flow=use_flow)
        daily, orders = simulate(panel, scores, cfg, hold_rank=hold_rank)
        summary, ic = evaluate(scores, frame, daily, orders, cfg)
        report["results"][name] = summary
        tables[name] = {"scores": scores, "daily": daily, "orders": orders, "ic": ic}
    price, flow = report["results"].values()
    report["flow_minus_price"] = {
        k: flow[k] - price[k] if None not in (flow[k], price[k]) else None
        for k in ("net_return", "max_drawdown", "rank_ic", "fees_cny", "one_way_turnover")
    }
    content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    for name, outputs in tables.items():
        path = out / name
        path.mkdir(parents=True)
        for stem, table in outputs.items():
            table.to_csv(path / f"{stem}.csv", index=False)
    (out / "summary.json").write_text(content + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Generate synthetic software-test data")
    source.add_argument("--csv", type=Path, help="Validated daily panel in CNY")
    parser.add_argument("--config", type=Path, help="TOML settings (otherwise built-in defaults)")
    parser.add_argument("--out", type=Path, required=True, help="New or empty output directory")
    parser.add_argument(
        "--hold-rank", type=int, help="Keep existing positions through this rank (default: top_k)"
    )
    args = parser.parse_args(argv)
    try:
        cfg = Config.load(args.config)
        panel = make_demo(seed=cfg.seed) if args.demo else load_panel(args.csv)
        label = "synthetic" if args.demo else "user_csv"
        result = run_experiment(panel, cfg, args.out, label, hold_rank=args.hold_rank)
    except (ValueError, TypeError, OSError) as err:
        parser.error(str(err))
    if args.demo:
        print("模拟数据仅用于验证软件流程，不代表 A 股策略收益。")
    for name, metrics in result["results"].items():
        print(
            f"{name:12}  累计收益 {metrics['net_return']:.2%}  最大回撤 {metrics['max_drawdown']:.2%}"
            f"  成交 {metrics['filled_orders']} 笔  风控暂停 {metrics['risk_halted']}"
        )
    print(f"完整结果见 {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
