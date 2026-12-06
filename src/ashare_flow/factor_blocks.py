"""Four independent, close-of-session feature blocks for matched ablations."""

import numpy as np
import pandas as pd

BLOCKS = {
    "F1": ["flow_streak_10d", "flow_accel_3d", "flow_price_gap_5d"],
    "F2": ["peer_excess_5d", "peer_excess_20d", "market_excess_20d"],
    "F3": ["quiet_pullback", "active_breakout", "amount_z_20d"],
    "F4": ["downside_rms_20d", "drawdown_20d", "idio_vol_20d"],
}


def _roll(values, symbol, days=20, method="mean"):
    window = values.groupby(symbol, sort=False).rolling(days)
    return window.agg(method).droplevel(0).reindex(values.index)


def _peer_excess(frame, days):
    ret = frame[f"ret_{days}d"]
    observed = ret.where(frame.eligible)
    peers = observed.groupby([frame.date, frame.industry], sort=False)
    count = peers.transform("count") - observed.notna().astype(int)
    total = peers.transform("sum") - observed.fillna(0.0)
    return ret - total / count.where(count > 0)


def _residual_volatility(stock, benchmark, symbol):
    """20-session OLS with an intercept. Two fitted coefficients cost two df."""
    x, y = benchmark, stock
    m = _roll(pd.DataFrame({"x": x, "y": y, "xx": x * x, "yy": y * y, "xy": x * y}), symbol)
    var_x = m.xx - m.x**2
    cov = m.xy - m.x * m.y
    residual = m.yy - m.y**2 - cov**2 / var_x.where(var_x > 1e-16)
    return np.sqrt(residual.clip(lower=0) * 20 / 18)


def add_blocks(frame: pd.DataFrame, index: pd.Series) -> pd.DataFrame:
    """Append F1–F4 to the sorted build_features output without changing the pool."""
    if not frame.date.is_monotonic_increasing or frame.duplicated(["date", "symbol"]).any():
        raise ValueError("Expected chronological, unique symbol sessions")
    if not index.index.is_unique:
        raise ValueError("Duplicate benchmark sessions")
    close = index.reindex(pd.DatetimeIndex(frame.date.unique()))
    if close.isna().any() or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Missing or invalid benchmark close")

    out = frame.copy()
    symbol, flow = frame.symbol, frame.flow_1d
    ordinal = frame.groupby("symbol", sort=False).cumcount() + 1
    last_reset = ordinal.where(~flow.gt(0)).groupby(symbol, sort=False).ffill().fillna(0)
    streak = (ordinal - last_reset).clip(upper=10)
    out["flow_streak_10d"] = streak.where(_roll(flow, symbol, 10).notna())
    recent = _roll(flow, symbol, 3)
    out["flow_accel_3d"] = recent - recent.groupby(symbol, sort=False).shift(3)
    ranks = frame[["flow_5d", "ret_5d"]].where(frame.eligible).groupby(frame.date).rank(pct=True)
    out["flow_price_gap_5d"] = ranks.flow_5d - ranks.ret_5d

    for days in (5, 20):
        out[f"peer_excess_{days}d"] = _peer_excess(frame, days)
    out["market_excess_20d"] = frame.ret_20d - frame.date.map(
        close.pct_change(20, fill_method=None)
    )

    price = frame.close * frame.adj_factor
    high = frame.high * frame.adj_factor
    prior_high = _roll(high.groupby(symbol, sort=False).shift(1), symbol, method="max")
    relative_amount = frame.amount_ratio_20d - 1
    out["quiet_pullback"] = (-frame.ret_1d).clip(lower=0) * (-relative_amount).clip(lower=0)
    out["active_breakout"] = (price / prior_high - 1).clip(lower=0) * relative_amount.clip(lower=0)
    prior = frame.amount.groupby(symbol, sort=False).shift(1)
    std = _roll(prior, symbol, method="std")
    out["amount_z_20d"] = (frame.amount - _roll(prior, symbol)) / std.where(std > 0)

    out["downside_rms_20d"] = np.sqrt(_roll(frame.ret_1d.clip(upper=0) ** 2, symbol))
    out["drawdown_20d"] = 1 - price / _roll(price, symbol, method="max")
    market_return = frame.date.map(close.pct_change(fill_method=None))
    out["idio_vol_20d"] = _residual_volatility(frame.ret_1d, market_return, symbol)
    cols = [col for block in BLOCKS.values() for col in block]
    out[cols] = out[cols].replace([np.inf, -np.inf], np.nan)
    return out
