"""Point-in-time industry strength, large-order pressure and joint signals."""

import numpy as np
import pandas as pd

SECTORS = {
    "S1": ["sector_excess_5d", "sector_excess_20d", "sector_up_share_5d"],
    "S2": ["sector_flow_5d", "sector_flow_20d", "sector_inflow_share_5d"],
    "S3": ["joint_excess_5d", "joint_flow_5d", "joint_strength_5d"],
}
SECTORS["S4"] = SECTORS["S1"] + SECTORS["S2"] + SECTORS["S3"]


def _others(observed, groups):
    """Column-specific means of at least two observed peers, excluding this row."""
    grouped = observed.groupby(groups, sort=False, observed=True, dropna=False)
    count = grouped.transform("count") - observed.notna().astype(int)
    total = grouped.transform("sum") - observed.fillna(0.0)
    return total / count.where(count >= 2)


def add_sectors(frame: pd.DataFrame) -> pd.DataFrame:
    """Append S1–S3 without filtering candidates or changing existing features.

    Each stock's 20-session flow history follows its symbol. Grouping uses only
    the industry and eligibility known at the current close, even after a move.
    """
    if not frame.date.is_monotonic_increasing or frame.duplicated(["date", "symbol"]).any():
        raise ValueError("Expected chronological, unique symbol sessions")
    out = frame.copy()
    values = frame[["ret_5d", "ret_20d", "flow_5d", "flow_1d"]].replace([np.inf, -np.inf], np.nan)
    flow = values.pop("flow_1d")
    daily = frame.date.ne(frame.date.shift()).cumsum()
    contiguous = daily - daily.groupby(frame.symbol, sort=False).shift(19) == 19
    flow20 = flow.groupby(frame.symbol, sort=False).rolling(20).mean().droplevel(0)
    values["flow_20d"] = flow20.reindex(frame.index).where(contiguous)
    for name, share in [("ret_5d", "up"), ("flow_5d", "inflow")]:
        values[share] = values[name].gt(0).astype(float).where(values[name].notna())

    observed = values.where(frame.eligible)
    market = _others(observed[["ret_5d", "ret_20d"]], frame.date)
    industry = frame.industry.astype("string").str.strip()
    industry = industry.mask(industry.str.startswith("unclassified") | industry.eq(""))
    peers = _others(observed.where(industry.notna()), [frame.date, industry])

    out["sector_excess_5d"] = peers.ret_5d - market.ret_5d
    out["sector_excess_20d"] = peers.ret_20d - market.ret_20d
    out["sector_up_share_5d"] = peers.up
    out["sector_flow_5d"] = peers.flow_5d
    out["sector_flow_20d"] = peers.flow_20d
    out["sector_inflow_share_5d"] = peers.inflow
    out["joint_excess_5d"] = np.minimum(values.ret_5d - market.ret_5d, out.sector_excess_5d)
    out["joint_flow_5d"] = np.minimum(values.flow_5d, out.sector_flow_5d)
    out["joint_strength_5d"] = out.joint_excess_5d.clip(lower=0) * out.joint_flow_5d.clip(lower=0)
    return out
