"""Full CSI 300 sector weights from lagged snapshots and as-of industry intervals."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .history import _intervals


def _snapshots(root, signals):
    files = sorted((root / "index_weight").glob("*_000300.SH.csv"))
    if not files:
        raise ValueError("No CSI 300 snapshots")
    rows = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    rows["trade_date"] = pd.to_datetime(rows.trade_date.astype(str), format="%Y%m%d")
    dates = pd.DatetimeIndex(rows.trade_date.unique()).sort_values()
    loc = dates.searchsorted(signals, side="left") - 1
    if (loc < 0).any() or (signals - dates[loc] > pd.Timedelta(days=40)).any():
        raise ValueError("Missing or stale prior CSI 300 snapshot")
    prior = dates[loc]
    # Only the most recent strictly earlier snapshots can affect this replay.
    chosen = rows.loc[rows.trade_date.isin(prior)].copy()
    if not chosen.index_code.eq("000300.SH").all():
        raise ValueError("Unexpected benchmark code")
    chosen["weight"] = pd.to_numeric(chosen.weight, errors="raise")
    snapshots = {}
    for date, group in chosen.groupby("trade_date"):
        if len(group) != 300 or group.con_code.nunique() != 300:
            raise ValueError(f"Expected 300 distinct constituents on {date.date()}")
        weights = group.set_index("con_code").weight
        total = weights.sum()
        # The source rounds each of 300 percentage weights to at least three decimals.
        if (
            not np.isfinite(weights).all()
            or (weights <= 0).any()
            or abs(total - 100) > 0.15 + 1e-10
        ):
            raise ValueError(f"Invalid percentage weights on {date.date()}")
        snapshots[date] = weights / total
    return prior, snapshots


def benchmark_weights(
    root: Path, qlib_zip: Path, signals: pd.DatetimeIndex
) -> dict[pd.Timestamp, dict[str, float]]:
    """Estimate sector weights at each signal close. Include all boards and unknowns."""
    if signals.hasnans or not signals.is_unique or not signals.equals(signals.normalize()):
        raise ValueError("Expected unique signal dates")
    if signals.empty:
        return {}
    dates = signals.sort_values()
    prior, snapshots = _snapshots(root, dates)
    symbols = pd.Index(sorted({s for weights in snapshots.values() for s in weights.index}))
    sectors = pd.DataFrame(None, index=dates, columns=symbols, dtype=object)
    with ZipFile(qlib_zip) as archive:
        for path in sorted(archive.namelist()):
            if path.startswith("cn_data/industry/") and path.endswith(".SI.txt"):
                _intervals(archive, path, dates, symbols, sectors, Path(path).stem)
    result = {}
    for date, snapshot in zip(dates, prior, strict=True):
        weights = snapshots[snapshot]
        industry = sectors.loc[date, weights.index].fillna("unknown")
        result[date] = weights.groupby(industry).sum().to_dict()
    return result
