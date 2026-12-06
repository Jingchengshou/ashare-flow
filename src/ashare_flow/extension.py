"""Price-only continuation of the fixed historical panel through 2026-09-30."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .data import COLUMNS, FLOWS, PRICES, validate_panel
from .history import EXCHANGES, _intervals, _reference

CUTOFF = pd.Timestamp("2026-06-12")
END = pd.Timestamp("2026-09-30")


def _lagged_members(archive, calendar, dates):
    """Use membership known on the previous exchange session, even across holidays."""
    path = "cn_data/instruments/csi300.txt"
    names = sorted({row.split()[0] for row in archive.read(path).decode().splitlines()})
    locs = calendar.get_indexer(dates)
    if (locs < 1).any():
        raise ValueError("Missing previous exchange session")
    prior = calendar[locs - 1]
    active = pd.DataFrame(False, index=prior, columns=names)
    _intervals(archive, path, prior, names, active, True)
    if not active.sum(axis=1).eq(300).all():
        raise ValueError("Incomplete CSI 300 membership")
    return active.loc[:, active.any() & active.columns.str.startswith(("60", "00"))].set_axis(dates)


def _price_bars(archive, calendar, dates, symbols):
    ref = _reference(archive, dates, symbols)
    for field in ["high", "low", "volume", "vwap"]:
        values = {}
        for symbol in symbols:
            path = f"cn_data/features/{symbol}/{field}.day.bin"
            raw = np.frombuffer(archive.read(path), dtype="<f4")
            start = int(raw[0])
            values[symbol] = pd.Series(raw[1:], index=calendar[start : start + len(raw) - 1])
        ref[field] = pd.DataFrame(values).reindex(dates).to_numpy(dtype=float).ravel()
    live = ref.open.notna()
    fields = [*PRICES, "volume", "vwap", "factor", "up_limit", "down_limit"]
    if ref.loc[live, fields].isna().any().any() or ref.loc[~live, PRICES].notna().any().any():
        raise ValueError("Partial quote or missing price band")
    # This archive stores raw yuan prices and volume in hundreds of shares.
    ref[PRICES] = ref[PRICES].round(2)
    ref["amount"] = (ref.volume * ref.vwap * 100).where(live, 0.0)
    ref["can_buy"] = live & ref.open.lt(ref.up_limit.round(2))
    ref["can_sell"] = live & ref.open.gt(ref.down_limit.round(2))
    ref["adj_factor"] = ref.factor.where(live).groupby(level="symbol").ffill()
    carried = ref.close.groupby(level="symbol").ffill()
    for field in PRICES:
        ref.loc[~live, field] = carried[~live]
    ref["lot_size"] = 100
    ref[FLOWS] = np.nan
    return ref, live


def _check_overlap(panel, ref, begin):
    original = panel.loc[
        (panel.date >= begin) & panel.amount.gt(0) & ~panel.symbol.isin(EXCHANGES)
    ].set_index(["date", "symbol"])
    parallel = ref.reindex(original.index)
    if original.empty or not np.allclose(
        parallel[PRICES + ["adj_factor"]], original[PRICES + ["adj_factor"]], rtol=0, atol=1e-7
    ):
        raise ValueError("Archive prices or adjustment factors differ from original data")
    errors = (parallel.amount / original.amount - 1).abs()
    if errors.isna().any() or errors.max() > 1e-5:
        raise ValueError("Turnover unit check failed")
    return len(original), float(errors.max())


def extend_panel(panel: pd.DataFrame, qlib_zip: Path) -> tuple[pd.DataFrame, dict]:
    """Append fresh sessions; give new symbols 21 ineligible warm-up dates only.

    Verify overlapping OHLC, factors and yuan turnover before accepting the new feed.
    The original observations, including their eligibility, remain unchanged.
    """
    if panel.date.max() != CUTOFF:
        raise ValueError("Expected the original panel through 2026-06-12")
    original = pd.Index(sorted(panel.symbol.unique()))
    with ZipFile(qlib_zip) as archive:
        calendar = pd.to_datetime(archive.read("cn_data/calendars/day.txt").decode().split())
        dates = calendar[(calendar > CUTOFF) & (calendar <= END)]
        if dates.empty or dates[-1] != END or CUTOFF not in calendar:
            raise ValueError("Incomplete continuation calendar")
        warm = calendar[calendar <= CUTOFF][-21:]
        active = _lagged_members(archive, calendar, dates)
        new = active.columns.difference(original)
        symbols = original.union(new).difference(EXCHANGES)
        all_dates = warm.append(dates)
        ref, live = _price_bars(archive, calendar, all_dates, symbols)
    overlap, error = _check_overlap(panel, ref, warm[0])
    member = active.reindex(index=all_dates, columns=symbols, fill_value=False).values.ravel()
    ref["eligible"] = member & live & ~ref.st
    # Carry forward the two previous mergers as non-buyable successor claims.
    blocks = [ref.reset_index()[COLUMNS]]
    last = panel.loc[panel.date == CUTOFF].set_index("symbol")
    for old, (_, successor, _) in EXCHANGES.items():
        if old not in original:
            continue
        claim = blocks[0].loc[blocks[0].symbol == successor].copy()
        claim["symbol"] = old
        claim["adj_factor"] *= last.at[old, "adj_factor"] / last.at[successor, "adj_factor"]
        claim[["eligible", "can_buy"]] = False
        blocks.append(claim)
    extra = validate_panel(pd.concat(blocks, ignore_index=True))
    fresh = extra.loc[extra.date > CUTOFF]
    if fresh[FLOWS].notna().any().any():
        raise ValueError("Continuation is price-only")
    extra = extra.loc[(extra.date > CUTOFF) | extra.symbol.isin(new)]
    result = pd.concat([panel, extra], ignore_index=True).sort_values(
        ["date", "symbol"], ignore_index=True
    )
    counts = fresh.groupby("date").eligible.sum()
    audit = {
        "first": str(dates[0].date()),
        "last": str(dates[-1].date()),
        "sessions": len(dates),
        "new_symbols": len(new),
        "warmup_sessions": len(warm),
        "eligible_per_day": [int(counts.min()), int(counts.max())],
        "eligible_rows": int(counts.sum()),
        "missing_quotes_in_pool": int((member & ~live).sum()),
        "risk_warning_rows_excluded": int((member & ref.st).sum()),
        "overlap_bars": overlap,
        "max_amount_relative_error": error,
        "amount_formula": "volume * vwap * 100",
        "membership_lag": 1,
        "flow_available": False,
    }
    return result, audit
