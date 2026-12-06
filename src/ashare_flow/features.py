"""Close-of-session features. Every rolling window counts panel rows per symbol.

Amounts are in yuan. Large active trades proxy buying pressure, not account type.
Feed a complete trading calendar per symbol and point-in-time industry membership.
"""

import numpy as np
import pandas as pd

BASE_FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "vol_20d",
    "amount_ratio_20d",
    "range_1d",
]
FLOW_FEATURES = [
    "flow_1d",
    "flow_5d",
    "flow_positive_5d",
    "flow_impact_resid",
    "peer_flow_1d",
]


def _impact_residual(flow: pd.Series, ret: pd.Series, symbol: pd.Series) -> pd.Series:
    """OLS with intercept on the 20 prior sessions. Today's point is out of fit."""
    moments = pd.DataFrame({"x": flow, "y": ret, "xx": flow * flow, "xy": flow * ret})
    past = moments.groupby(symbol, sort=False).shift(1)
    m = past.groupby(symbol, sort=False).rolling(20).mean().droplevel(0)
    variance = m.xx - m.x**2
    beta = (m.xy - m.x * m.y) / variance.where(variance > 1e-12)
    return ret - (m.y + beta * (flow - m.x))


def _peer_flow(frame: pd.DataFrame) -> pd.Series:
    """Same-day average across other eligible industry members with observed flow."""
    observed = frame["flow_1d"].where(frame["eligible"].astype(bool))
    group = observed.groupby([frame["date"], frame["industry"]], sort=False)
    n = group.transform("count") - observed.notna().astype(int)
    # Missing own flow contributes neither an amount nor an observation to the group.
    total = group.transform("sum") - observed.fillna(0.0)
    return total / n.where(n > 0)


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Append price, liquidity and order-flow features available after each close.

    Missing order data, zero turnover, incomplete windows and undefined regressions
    remain NaN. No row is dropped and no feature consults future tradability.
    """
    out = panel.sort_values(["date", "symbol"], ignore_index=True).copy()
    symbol = out["symbol"]
    price = out["close"] * out["adj_factor"]
    by_symbol = price.groupby(symbol, sort=False)
    for days in (1, 5, 20):
        out[f"ret_{days}d"] = price / by_symbol.shift(days) - 1

    ret = out["ret_1d"]
    out["vol_20d"] = ret.groupby(symbol, sort=False).rolling(20).std().droplevel(0)
    amount = out["amount"]
    prior = amount.groupby(symbol, sort=False).shift(1)
    typical = prior.groupby(symbol, sort=False).rolling(20).mean().droplevel(0)
    out["amount_ratio_20d"] = amount / typical.where(typical > 0)
    out["range_1d"] = (out["high"] - out["low"]) / out["close"]

    # The four active-order fields must all be present. This is a custom imbalance,
    # not the vendor's aggregate net-flow field.
    net = (
        out["buy_lg_amount"]
        + out["buy_elg_amount"]
        - out["sell_lg_amount"]
        - out["sell_elg_amount"]
    )
    flow = net / amount.where(amount > 0)
    out["flow_1d"] = flow
    positive = (flow > 0).astype(float).where(flow.notna())
    recent = pd.DataFrame({"flow_5d": flow, "flow_positive_5d": positive})
    out[recent.columns] = recent.groupby(symbol, sort=False).rolling(5).mean().droplevel(0)
    out["flow_impact_resid"] = _impact_residual(flow, ret, symbol)
    out["peer_flow_1d"] = _peer_flow(out)
    features = BASE_FEATURES + FLOW_FEATURES
    out[features] = out[features].replace([np.inf, -np.inf], np.nan)
    return out
