"""Convert local Tushare daily and moneyflow exports to a research panel."""

import argparse
from pathlib import Path

import pandas as pd

from .data import COLUMNS, FLAGS, FLOWS, PRICES, validate_panel

KEYS = ["ts_code", "trade_date"]
META = ["industry", *FLAGS, "adj_factor", "lot_size", "is_halted"]


def _read(path: str | Path, fields: list[str]) -> pd.DataFrame:
    df = pd.read_csv(
        path, usecols=KEYS + fields, dtype={**dict.fromkeys(KEYS, str), "industry": str}
    )
    if df[KEYS].isna().any().any():
        raise ValueError(f"Missing ts_code or trade_date in {path}")
    df["ts_code"] = df.ts_code.str.strip()
    df["trade_date"] = pd.to_datetime(df.trade_date, format="ISO8601")
    return df


def convert(daily: str | Path, flow: str | Path, metadata: str | Path) -> pd.DataFrame:
    """Use metadata as the point-in-time universe. Preserve missing moneyflow rows."""
    df = _read(metadata, META).sort_values(KEYS)
    bars = _read(daily, [*PRICES, "amount"])
    flows = _read(flow, FLOWS)
    df = df.merge(bars, on=KEYS, how="left", validate="1:1", indicator=True)
    df = df.merge(flows, on=KEYS, how="left", validate="1:1")
    halt = (
        df.is_halted.astype(str)
        .str.strip()
        .str.lower()
        .map({"1": True, "0": False, "true": True, "false": False})
    )
    if halt.isna().any():
        raise ValueError("is_halted must be true/false or 1/0")
    absent = df["_merge"].eq("left_only")
    if (absent & ~halt).any():
        raise ValueError("Missing daily bar outside an explicit halt")
    if (df.amount.eq(0).ne(halt) & ~absent).any():
        raise ValueError("Daily turnover contradicts is_halted")
    carried = df.groupby("ts_code", sort=False).close.ffill()
    if carried[absent].isna().any():
        raise ValueError("Cannot carry a halt without a previous close")
    for price in PRICES:
        df.loc[absent, price] = carried[absent]
    df.loc[absent, "amount"] = 0
    df["amount"] = pd.to_numeric(df.amount) * 1_000  # daily: thousand yuan
    df[FLOWS] = df[FLOWS].apply(pd.to_numeric) * 10_000  # moneyflow: ten thousand yuan
    df = df.rename(columns={"ts_code": "symbol", "trade_date": "date"})
    return validate_panel(df[COLUMNS])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("daily", "flow", "metadata", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.resolve() in {p.resolve() for p in (args.daily, args.flow, args.metadata)}:
        parser.error("--out must differ from the input paths")
    panel = convert(args.daily, args.flow, args.metadata)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    panel.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
