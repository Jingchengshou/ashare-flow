"""Five close-of-session market states for the round-five sizing experiment."""

import numpy as np
import pandas as pd

CAPS = {"strong": 1.0, "moderate": 0.85, "range": 0.60, "decline": 0.30, "stress": 0.10}


def market_states(close: pd.Series) -> pd.DataFrame:
    """Use a complete exchange calendar. Leave the first 59 sessions unclassified."""
    days = close.index
    if (
        not isinstance(days, pd.DatetimeIndex)
        or days.hasnans
        or not days.is_monotonic_increasing
        or not days.normalize().is_unique
        or not days.equals(days.normalize())
    ):
        raise ValueError("Expected unique chronological trading dates")
    if close.empty or close.isna().any() or not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Missing or invalid benchmark close")
    ma20, ma60 = close.rolling(20).mean(), close.rolling(60).mean()
    votes = (
        (close > ma20).astype(int)
        + (ma20 > ma60).astype(int)
        + (close > close.shift(20)).astype(int)
    )
    stress = (close <= close.shift(5) * 0.94) | (close <= close.rolling(60).max() * 0.88)
    state = votes.map({0: "decline", 1: "range", 2: "moderate", 3: "strong"})
    state = state.mask(stress, "stress").where(ma60.notna())
    return pd.DataFrame(
        {"votes": votes.where(ma60.notna()), "state": state, "market_cap": state.map(CAPS)}
    )
