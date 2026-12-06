"""Replay the original A-share book and preserve independently auditable outputs."""

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from .backtest import quote_days, simulate
from .buffer_study import execution_stats
from .diagnostics import _metrics
from .policies import historical_fees
from .portfolio_study import align_cash

SCENARIOS = {"5": 5, "10": 10, "20": 20, "delay": 5}
RANKS = {"B1": 45, "B2": 60}


def save_csv(frame, path, *, index=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    frame.to_csv(temporary, index=index, lineterminator="\n")
    temporary.replace(path)


def nav_metrics(equity):
    result = _metrics(equity, equity.pct_change(fill_method=None).iloc[1:])
    result["daily_returns"] = len(equity) - 1
    if result["daily_returns"] < 252:
        result["sharpe_zero_rf"] = None
    result["research_target"] = (
        result["annualized_return"] is not None
        and result["sharpe_zero_rf"] is not None
        and result["annualized_return"] > 0.20
        and result["max_drawdown"] < 0.20
        and result["sharpe_zero_rf"] > 1
    )
    return result


def replay(panel, scores, cfg, arm, scenario, folder, *, prepared=None):
    """One independent path. In delay stress, only the scheduled order shifts."""
    from .v2_evaluation import pressure_report, reconstruct_ledger, terminal_stress

    if prepared is None:
        prepared = tuple(quote_days(panel.loc[panel.date.ge(scores.date.min())]))
    dates = pd.DatetimeIndex([day for day, _ in prepared])
    delay_sessions = int(scenario == "delay")
    settings = replace(cfg, slippage_bps=SCENARIOS[scenario])
    last = {}

    def observe(day, weights, quotes):
        if day == dates[-1]:
            last.update(
                {
                    symbol: weight
                    for symbol, weight in weights.items()
                    if not quotes[symbol].can_sell
                }
            )

    daily, orders = simulate(
        panel,
        scores,
        settings,
        hold_rank=RANKS[arm],
        fee_schedule=historical_fees,
        prepared_days=prepared,
        execution_delay_sessions=delay_sessions,
        observe_close=observe,
    )
    daily = align_cash(daily, dates, cfg.initial_cash)
    equity = daily.set_index("date").equity
    blocked = {symbol: weight * float(equity.iloc[-1]) for symbol, weight in last.items()}
    end_quotes = prepared[-1][1]
    suspended = {
        symbol: value for symbol, value in blocked.items() if end_quotes[symbol].amount == 0
    }
    filled = orders.quantity.gt(0)
    pressure = pressure_report(daily)
    if pressure["touched"]:
        _, risk_holdings = reconstruct_ledger(panel, daily, orders, cfg.initial_cash)
        pressure = pressure_report(daily, holdings=risk_holdings)
    stats = {
        **nav_metrics(equity),
        **execution_stats(daily, orders, panel),
        "first_halted": _first_date(daily.loc[daily.halted, "date"]),
        "pressure": pressure,
        "order_counts": orders.groupby(["side", "status"]).size().unstack(fill_value=0).to_dict(),
        "part_fills": int((filled & orders.quantity.lt(orders.requested)).sum()),
        "blocked_sells": int((orders.side.eq("sell") & orders.status.eq("blocked")).sum()),
        "terminal": terminal_stress(daily, blocked, suspended_positions=suspended),
    }
    save_csv(daily, folder / "daily.csv")
    save_csv(orders, folder / "orders.csv")
    return stats, equity, daily, orders


def _first_date(series):
    return None if series.empty else series.iloc[0].date().isoformat()


def ensure_same_reference(actual, expected):
    """Verify the published unrounded numeric and peak/trough fields."""
    disagreements = {}
    for key in (
        "net_return",
        "max_drawdown",
        "peak",
        "trough",
        "turnover",
        "cost_cny",
        "slippage_cny",
        "fees_cny",
        "filled_orders",
        "annualized_return",
        "sharpe_zero_rf",
    ):
        left, right = actual[key], expected[key]
        if left is None or right is None or isinstance(right, str):
            same = left == right
        else:
            same = bool(np.isclose(left, right, rtol=1e-12, atol=1e-12))
        if not same:
            disagreements[key] = {"observed": left, "reference": right}
    return disagreements
