"""Offline adapter for the 2016–26 CSI 300 main-board research sample.

No network, credentials, or live orders. See docs/first-study.md for source
versions. This adapter expects the documented archive layout and date range.
"""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .data import COLUMNS, FLOWS, PRICES, validate_panel

# Exchanged A shares become tradable on these dates. Retain the claim under
# its old key for liquidation only, valued with the successor's quotes.
EXCHANGES = {
    "600005.SH": ("2017-02-27", "600019.SH", 0.56),
    "600068.SH": ("2021-09-28", "601868.SH", 4.4337),
    "600837.SH": ("2025-03-17", "601211.SH", 0.62),
    "601989.SH": ("2025-09-16", "600150.SH", 0.1339),
}


def _membership(weights, dates):
    """Activate a full snapshot strictly after the date on the snapshot."""
    if weights.duplicated(["trade_date", "con_code"]).any():
        raise ValueError("Duplicate constituent")
    matrix = pd.crosstab(weights.trade_date, weights.con_code)
    matrix.index = pd.to_datetime(matrix.index.astype(str), format="%Y%m%d")
    matrix = matrix.sort_index()
    prior = matrix.index.searchsorted(dates, side="left") - 1
    if min(prior) < 0 or (dates - matrix.index[prior]).days.max() > 40:
        raise ValueError("Missing or stale prior membership snapshot")
    active = matrix.iloc[prior].set_axis(dates).astype(bool)
    return active.loc[:, active.any() & active.columns.str.startswith(("60", "00"))]


def _cross_sections(root, dates, symbols, daily_roots=None):
    """Filter each day's complete CSVs before concatenation to bound memory."""
    chunks = []
    for day in dates:

        def read(name, cols, day=day):
            source = root if daily_roots is None else daily_roots[day]
            path = source / name / f"{day:%Y%m%d}.csv"
            raw = pd.read_csv(path, usecols=["ts_code", "trade_date", *cols])
            if not raw.trade_date.eq(int(day.strftime("%Y%m%d"))).all():
                raise ValueError(f"Unexpected date in {path}")
            return raw.set_index("ts_code", verify_integrity=True)[cols].reindex(symbols)

        quotes = read("daily", [*PRICES, "amount"])
        flows = read("moneyflow", FLOWS)
        chunks.append(pd.concat([quotes, flows], axis=1))
    frame = pd.concat(chunks, keys=dates, names=["date", "symbol"])
    frame["amount"] *= 1_000
    frame[FLOWS] *= 10_000
    return frame


def _intervals(archive, path, dates, symbols, output, value):
    for line in archive.read(path).decode().splitlines():
        symbol, start, end = line.split()
        if symbol in symbols:
            output.loc[start:end, symbol] = value


def _reference(archive, dates, symbols):
    """Qlib binary vectors begin with a float32 exchange-calendar offset."""
    cal = pd.to_datetime(archive.read("cn_data/calendars/day.txt").decode().split())
    if not cal[(cal >= dates[0]) & (cal <= dates[-1])].equals(dates):
        raise ValueError("Exchange calendars disagree")
    fields = {}
    for field in ["open", "close", "factor", "up_limit", "down_limit"]:
        series = {}
        for symbol in symbols:
            name = f"cn_data/features/{symbol}/{field}.day.bin"
            values = np.frombuffer(archive.read(name), dtype="<f4")
            i = int(values[0])
            series[symbol] = pd.Series(values[1:], index=cal[i : i + len(values) - 1])
        table = pd.DataFrame(series).reindex(dates)
        fields[field] = table.to_numpy(dtype=float).ravel()
    st = pd.DataFrame(False, index=dates, columns=symbols)
    _intervals(archive, "cn_data/instruments/st.txt", dates, symbols, st, True)
    fields["st"] = st.values.ravel()
    industry = pd.DataFrame(None, index=dates, columns=symbols, dtype=object)
    for path in sorted(archive.namelist()):
        if path.startswith("cn_data/industry/") and path.endswith(".SI.txt"):
            _intervals(archive, path, dates, symbols, industry, Path(path).stem)
    fields["industry"] = industry.values.ravel()
    return pd.DataFrame(
        fields, index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    )


def _exchange(df, old, effective, new, ratio):
    """Transition old holdings into successor share units without re-entry."""
    when = pd.Timestamp(effective)
    if old not in df.index.levels[1] or when > df.index.levels[0].max():
        return
    old_rows = df.xs(old, level="symbol")
    prior = old_rows.loc[old_rows.index < when, "adj_factor"].dropna()
    if prior.empty:
        raise ValueError(f"No prior claim history for {old}")
    successor = df.xs(new, level="symbol").loc[when:]
    if successor.empty or not successor.iloc[0].can_sell:
        raise ValueError(f"Unverified exchange day for {new}")
    ix = pd.IndexSlice[when:, old]
    for field in [*PRICES, "amount", "can_sell"]:
        df.loc[ix, field] = successor[field].to_numpy()
    df.loc[ix, "adj_factor"] = (
        prior.iloc[-1] * ratio * successor.adj_factor / successor.adj_factor.iloc[0]
    ).to_numpy()
    df.loc[ix, ["eligible", "can_buy"]] = False


def load_study(
    root: Path, qlib_zip: Path, *, start=20230103, end=20260612, additional_roots=()
):
    """Return validated daily rows plus an audit of coverage and reconciliation."""
    cal = pd.read_csv(root / "trade_cal.csv")
    daily_roots = None
    roots = (root, *additional_roots)
    if additional_roots:
        for other in additional_roots:
            other_calendar = pd.read_csv(other / "trade_cal.csv")
            if not cal.equals(other_calendar):
                raise ValueError("Different versions of the source trading calendar")
        daily_roots = _continuous_roots(roots, start, end)
    days = cal.loc[
        (cal.exchange == "SSE") & cal.is_open.eq(1) & cal.cal_date.between(start, end),
        "cal_date",
    ]
    dates = pd.DatetimeIndex(pd.to_datetime(days.astype(str))).sort_values()
    snapshots = _weight_snapshots(roots)
    weights = pd.concat([pd.read_csv(p) for p in snapshots])
    if not weights.groupby("trade_date").size().eq(300).all():
        raise ValueError("Incomplete CSI 300 snapshot")
    membership = _membership(weights, dates)
    symbols = membership.columns
    with ZipFile(qlib_zip) as archive:
        ref = _reference(archive, dates, symbols)
    df = _cross_sections(root, dates, symbols, daily_roots)
    live = df.open.notna()
    if not live.equals(ref.open.notna()):
        raise ValueError(
            f"Quote availability differs on {int((live != ref.open.notna()).sum())} rows"
        )
    for field in ("open", "close"):
        if not np.allclose(df.loc[live, field], ref.loc[live, field], atol=0.001, rtol=0):
            raise ValueError(f"Independent archive differs on {field}")
    if df.loc[live, PRICES + ["amount"]].isna().any().any():
        raise ValueError("Unexpected partial daily quote")
    # Ignore orphan order-flow records only after both quote archives agree.
    orphan = ~live & df[FLOWS].fillna(0).ne(0).any(axis=1)
    df.loc[orphan, FLOWS] = np.nan
    df["adj_factor"] = ref.factor.where(live).groupby(level="symbol").ffill()
    df["industry"] = ref.industry
    # Never assign unrelated stocks to a single 'unknown' peer group.
    for symbol in df.index.get_level_values("symbol")[df.industry.isna()].unique():
        mask = df.industry.isna() & (df.index.get_level_values("symbol") == symbol)
        df.loc[mask, "industry"] = f"unclassified_{symbol}"
    df["lot_size"] = 100
    df["eligible"] = membership.values.ravel() & live & ~ref.st
    df["can_buy"] = live & (df.open < ref.up_limit.round(2))
    df["can_sell"] = live & (df.open > ref.down_limit.round(2))
    if ref.loc[df.eligible, ["up_limit", "down_limit", "factor"]].isna().any().any():
        raise ValueError("Missing exchange bands or adjustment factor for eligible security")
    carried = df.close.groupby(level="symbol").ffill()
    for key in PRICES:
        df.loc[~live, key] = carried[~live]
    df.loc[~live, "amount"] = 0
    for old, event in EXCHANGES.items():
        _exchange(df, old, *event)
    # Validate each listing cohort from its own first real observation onward.
    df = df.dropna(subset=["close"]).reset_index()[COLUMNS]
    first = df.groupby("symbol").date.transform("min")
    panel = pd.concat([validate_panel(g) for _, g in df.groupby(first)]).sort_values(
        ["date", "symbol"], ignore_index=True
    )
    active = panel.loc[panel.eligible]
    sizes = active.groupby("date").size()
    audit = {
        "first": str(dates[0].date()),
        "last": str(dates[-1].date()),
        "sessions": len(dates),
        "symbols": len(symbols),
        "rows": len(panel),
        "matched_live_bars": int(live.sum()),
        "eligible_rows": len(active),
        "eligible_per_day": [int(sizes.min()), int(sizes.max())],
        "eligible_flow_coverage": float(active[FLOWS].notna().all(axis=1).mean()),
        "unclassified_eligible_rows": int(active.industry.str.startswith("unclassified").sum()),
        "risk_warning_rows_excluded": int((membership.values.ravel() & ref.st).sum()),
        "missing_quotes_in_pool": int((membership.values.ravel() & ~live).sum()),
    }
    if orphan.any():
        audit["orphan_flows_excluded"] = int(orphan.sum())
    return panel, audit


def _weight_snapshots(roots):
    files = {}
    for root in roots:
        for path in sorted((root / "index_weight").glob("*_000300.SH.csv")):
            first = files.setdefault(path.name, path)
            if first != path and first.read_bytes() != path.read_bytes():
                raise ValueError(f"Conflicting constituent snapshots: {path.name}")
    return list(files.values())


def _continuous_roots(roots, start, end):
    sources = {}
    for root in roots:
        for daily in sorted((root / "daily").glob("????????.csv")):
            if not daily.stem.isdigit() or not start <= int(daily.stem) <= end:
                continue
            flow = root / "moneyflow" / daily.name
            if not flow.is_file():
                raise FileNotFoundError(flow)
            day = pd.to_datetime(daily.stem, format="%Y%m%d")
            previous = sources.setdefault(day, root)
            if previous != root and (
                daily.read_bytes() != (previous / "daily" / daily.name).read_bytes()
                or flow.read_bytes() != (previous / "moneyflow" / flow.name).read_bytes()
            ):
                raise ValueError(f"Conflicting raw observations on {day.date()}")
    return sources
