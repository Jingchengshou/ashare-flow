"""Midweek restoration gates and matched, one-week-at-a-time ledger diagnostics."""

import numpy as np
import pandas as pd

from .backtest import simulate
from .policies import historical_fees


def rebound_gate(index, market_cap):
    """At the close, require rapid appreciation and a transition out of a low cap."""
    if not index.index.equals(market_cap.index):
        raise ValueError("Align closing prices and market limits before identifying rebounds")
    fast = (index >= 1.02 * index.shift(1)) | (index >= 1.03 * index.shift(3))
    prior = market_cap.shift(1)
    return fast & (prior <= 0.60) & (market_cap > prior)


def matched_weeks(panel, scores, cfg, prepared, rank, caps, flags, daily, orders, target):
    """Suppress only one interval's top-ups at a time, preserving the prior path.

    The end point is the next weekly signal close, before its trades. Identify
    add-on fills by excluding every scheduled next-open execution date.
    """
    actual = daily.set_index("date").equity
    days = actual.index
    signals = pd.DatetimeIndex(scores.date.unique()).sort_values()
    scheduled = days[1:][days[:-1].isin(signals)]
    fills = orders.loc[
        orders.side.eq("buy") & orders.quantity.gt(0) & ~orders.date.isin(scheduled)
    ].copy()
    fills["interval"] = signals.searchsorted(fills.date, side="left") - 1
    fills["notional"] = fills.quantity * fills.price
    fills["cost"] = fills.fee + fills.notional * cfg.slippage_bps / (10_000 + cfg.slippage_bps)
    rows = []
    calendar = pd.DatetimeIndex([date for date, _ in prepared])

    def without_interval(start, end, stop):
        alternative = flags.copy()
        alternative.loc[(flags.index > start) & (flags.index < end)] = False
        counter, _ = simulate(
            panel,
            scores,
            cfg,
            hold_rank=rank,
            prepared_days=prepared[:stop],
            fee_schedule=historical_fees,
            market_caps=caps,
            restore_on=alternative,
        )
        return counter

    for i, trades in fills.groupby("interval"):
        start = signals[i]
        end = signals[i + 1] if i + 1 < len(signals) else None
        delta = None
        if end is not None:
            stop = calendar.searchsorted(end, side="right")
            counter = without_interval(start, end, stop)
            shadow = counter.set_index("date").equity
            if shadow.index[-1] != end or not np.isclose(
                shadow.at[start], actual.at[start], rtol=0, atol=1e-7
            ):
                raise ValueError("Unmatched start or end on the counterfactual path")
            delta = float(actual.at[end] - shadow.at[end])
        rows.append(
            (
                start,
                end,
                trades.date.nunique(),
                len(trades),
                trades.notional.sum(),
                trades.cost.sum(),
                delta,
            )
        )
    episodes = pd.DataFrame(
        rows,
        columns=[
            "signal",
            "next_signal",
            "fill_days",
            "fills",
            "purchase_cny",
            "buy_cost_cny",
            "delta_cny",
        ],
    )
    episodes.to_csv(target / "weeks.csv", index=False)
    pnl = episodes.delta_cny.dropna().astype(float)
    # Post-hoc concentration check only. Never feed this date into a trading decision.
    omission = None
    if (pnl > 0).any():
        best = episodes.loc[pnl.idxmax()]
        counter = without_interval(best.signal, best.next_signal, len(calendar))
        omission = {
            "signal": str(best.signal.date()),
            "next_signal": str(best.next_signal.date()),
            "week_delta_cny": float(pnl.max()),
            "positive_share": float(pnl.max() / pnl[pnl > 0].sum()),
            "full_net_return": float(counter.equity.iloc[-1] / cfg.initial_cash - 1),
            "full_max_drawdown": float(counter.drawdown.max()),
        }
    return {
        "posthoc_best_week_omitted": omission,
        "fill_days": int(fills.date.nunique()),
        "fills": len(fills),
        "purchase_cny": float(fills.notional.sum()),
        "buy_cost_cny": float(fills.cost.sum()),
        "complete": len(pnl),
        "incomplete": len(episodes) - len(pnl),
        "negative": int((pnl < 0).sum()),
        "positive": int((pnl > 0).sum()),
        "loss_cny": float(pnl[pnl < 0].sum()),
        "gain_cny": float(pnl[pnl > 0].sum()),
    }
