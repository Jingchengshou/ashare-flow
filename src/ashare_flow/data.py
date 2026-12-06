"""Daily research panel. Prices are raw quotes and all money fields are in CNY."""

from pathlib import Path

import numpy as np
import pandas as pd

FLOWS = ["buy_lg_amount", "sell_lg_amount", "buy_elg_amount", "sell_elg_amount"]
PRICES = ["open", "high", "low", "close"]
FLAGS = ["eligible", "can_buy", "can_sell"]
COLUMNS = [
    "date",
    "symbol",
    *PRICES,
    "amount",
    *FLOWS,
    "industry",
    *FLAGS,
    "adj_factor",
    "lot_size",
]


def load_panel(path: str | Path) -> pd.DataFrame:
    """Read a UTF-8 CSV without dropping leading zeroes in stock identifiers."""
    return validate_panel(pd.read_csv(path, dtype={"symbol": str, "industry": str}))


def validate_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted copy. Require a row per symbol per supplied market date.

    The caller supplies the exchange calendar and point-in-time eligibility.
    A missing day for *every* symbol cannot be detected from this file alone.
    """
    missing = set(COLUMNS) - set(df)
    if missing or df.empty:
        raise ValueError(f"Expected a nonempty panel; missing columns: {sorted(missing)}")
    out = df.copy()
    for key in ("symbol", "industry"):
        if out[key].isna().any():
            raise ValueError(f"Missing {key}")
        out[key] = out[key].astype(str).str.strip()
        if out[key].eq("").any():
            raise ValueError(f"Blank {key}")
    dates = pd.to_datetime(out["date"].astype(str), format="ISO8601", errors="coerce")
    if (
        not pd.api.types.is_datetime64_dtype(dates.dtype)
        or dates.isna().any()
        or not dates.eq(dates.dt.normalize()).all()
    ):
        raise ValueError("Use date-only values such as 2024-01-31")
    out["date"] = dates
    if out.duplicated(["date", "symbol"]).any():
        raise ValueError("Duplicate (date, symbol)")
    if len(out) != dates.nunique() * out["symbol"].nunique():
        raise ValueError("Incomplete panel: provide all symbols on every supplied date")
    out = out.sort_values(["date", "symbol"], ignore_index=True)
    for key in FLAGS:
        values = out[key].astype(str).str.strip().str.lower()
        parsed = values.map({"true": True, "false": False, "1": True, "0": False})
        if parsed.isna().any():
            raise ValueError(f"{key} must contain only true/false or 1/0")
        out[key] = parsed.astype(bool)

    numeric = [*PRICES, "amount", "adj_factor", "lot_size"]
    for key in numeric + FLOWS:
        out[key] = pd.to_numeric(out[key], errors="raise")
    if not np.isfinite(out[numeric]).all().all() or (out[numeric] < 0).any().any():
        raise ValueError("Prices, amount, adj_factor and lot_size must be finite and nonnegative")
    if (out[[*PRICES, "adj_factor", "lot_size"]] == 0).any().any() or (out.lot_size % 1).any():
        raise ValueError(
            "Prices and adj_factor must be positive; lot_size must be a positive integer"
        )
    out["lot_size"] = out.lot_size.astype(int)
    if (out.high < out[PRICES].max(axis=1)).any() or (out.low > out[PRICES].min(axis=1)).any():
        raise ValueError("Inconsistent OHLC range")
    flows = out[FLOWS]
    if not flows.count(axis=1).isin([0, 4]).all():
        raise ValueError("Supply all four flow amounts together or leave all four missing")
    if not np.isfinite(flows.fillna(0)).all().all() or (flows < 0).any().any():
        raise ValueError("Flow amounts must be finite and nonnegative when available")

    halted = out.amount.eq(0)
    previous = out.groupby("symbol", sort=False).close.shift()
    if (
        out.loc[halted, ["can_buy", "can_sell"]].any().any()
        or flows.loc[halted].fillna(0).ne(0).any().any()
        or out.loc[halted, PRICES].nunique(axis=1).gt(1).any()
        or (halted & previous.notna() & out.close.ne(previous)).any()
    ):
        raise ValueError(
            "A halt needs flat carried prices, disabled trading and zero or missing flows"
        )
    return out


def make_demo(n_days: int = 500, n_symbols: int = 48, seed: int = 42) -> pd.DataFrame:
    """Generate fictional weekday bars for software tests, including a halt and a locked limit up."""
    if n_days < 1 or n_symbols < 1:
        raise ValueError("n_days and n_symbols must be positive")
    rng = np.random.default_rng(seed)
    shape = (n_days, n_symbols)
    industry = np.arange(n_symbols) % 6
    market = rng.normal(0.0002, 0.008, (n_days, 1))
    sector = rng.normal(0, 0.007, (n_days, 6))[:, industry]
    returns = (market + sector + rng.normal(0, 0.017, shape)).clip(-0.08, 0.08)
    opening_gap = rng.normal(0, 0.004, shape)
    base = rng.uniform(8, 40, n_symbols)
    close = np.empty(shape)
    can_buy = np.ones(shape, dtype=bool)
    can_sell = can_buy.copy()
    halt = (max(1, n_days * 3 // 5), 0)
    limit = (max(2, n_days * 4 // 5), n_symbols - 1)
    if n_days >= 2:
        returns[halt] = 0
        can_buy[halt] = can_sell[halt] = False
    if n_days >= 3:
        returns[limit] = 0.10
        can_buy[limit] = False
    for day in range(n_days):
        prior = close[day - 1] if day else base
        close[day] = np.round(prior * (1 + returns[day]), 2)
    prior = np.vstack([base, close[:-1]])
    opening = np.round(prior * (1 + opening_gap), 2)
    high = np.round(np.maximum(opening, close) * (1 + rng.uniform(0, 0.012, shape)), 2)
    low = np.round(np.minimum(opening, close) * (1 - rng.uniform(0, 0.012, shape)), 2)
    for field in (opening, high, low):
        field[~can_buy] = close[~can_buy]
    amount = rng.lognormal(18, 0.65, shape) * can_sell
    # Flow aligns with the current session only. No forward returns enter the generator.
    pressure = np.tanh(returns * 12 + rng.normal(0, 0.35, shape))
    large = amount * rng.uniform(0.18, 0.36, shape)
    extra = amount * rng.uniform(0.04, 0.18, shape)
    data = {
        "date": pd.bdate_range("2022-01-03", periods=n_days).repeat(n_symbols),
        "symbol": np.tile([f"DEMO{i:04}" for i in range(n_symbols)], n_days),
        "industry": np.tile([f"group_{i}" for i in industry], n_days),
        "eligible": True,
        "adj_factor": 1.0,
        "lot_size": 100,
    }
    for name, field in zip(
        [*PRICES, "amount", "can_buy", "can_sell"],
        [opening, high, low, close, amount, can_buy, can_sell],
        strict=True,
    ):
        data[name] = field.ravel()
    for name, field in zip(FLOWS, [large, large, extra, extra], strict=True):
        sign = 1 if name.startswith("buy") else -1
        data[name] = (field * (1 + sign * pressure) / 2).ravel()
    return validate_panel(pd.DataFrame(data, columns=COLUMNS))
