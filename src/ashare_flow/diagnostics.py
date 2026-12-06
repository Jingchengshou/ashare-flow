"""Matched daily NAV diagnostics for the order-flow ablation."""

import numpy as np
import pandas as pd


def _increment(gap: np.ndarray, seed: int) -> dict:
    """Resample the daily paired spread in overlapping 20-session blocks."""
    block, repeats = 20, 3000
    n = len(gap)
    result = {
        "annualized_mean": float(252 * gap.mean()) if n else None,
        "ci_low": None,
        "ci_high": None,
        "block_days": block,
        "resamples": 0,
        "observations": n,
    }
    if n < 2 * block:
        return result

    low, high = block_interval(gap, seed, block=block, repeats=repeats, scale=252)
    result.update(ci_low=float(low), ci_high=float(high), resamples=repeats)
    return result


def block_interval(gap, seed, *, block, repeats=3000, scale=1, alpha=0.05):
    """Percentile interval for a scaled paired mean, resampling contiguous blocks."""
    n = len(gap)
    if not 0 < alpha < 1:
        raise ValueError("Expected an error probability strictly between 0 and 1")
    if block < 1 or repeats < 1 or n < 2 * block or not np.isfinite(gap).all():
        raise ValueError("Expected finite differences and at least two complete blocks")
    # Sampling the difference keeps the two arms paired on every trading day.
    # Prefix sums avoid allocating a (repeats, n) array of daily returns.
    prefix = np.r_[0.0, gap.cumsum()]
    rng = np.random.default_rng(seed)
    lengths = np.minimum(block, n - np.arange(0, n, block))
    starts = rng.integers(0, n - block + 1, size=(repeats, len(lengths)))
    totals = (prefix[starts + lengths] - prefix[starts]).sum(axis=1)
    return np.quantile(totals * (scale / n), [alpha / 2, 1 - alpha / 2])


def _metrics(nav: pd.Series, returns: pd.Series) -> dict:
    drawdowns = 1 - nav / nav.cummax()
    trough = drawdowns.idxmax()
    peak = nav.loc[:trough].iloc[::-1].idxmax()
    growth = nav.iloc[-1] / nav.iloc[0]
    n = len(returns)
    std = returns.std() if n >= 2 else 0
    return {
        "net_return": float(growth - 1),
        "max_drawdown": float(drawdowns.loc[trough]),
        "peak": peak.date().isoformat(),
        "trough": trough.date().isoformat(),
        "sharpe_zero_rf": float(returns.mean() / std * np.sqrt(252)) if std > 1e-14 else None,
        "annualized_return": float(growth ** (252 / n) - 1) if n >= 252 else None,
    }


def compare_curves(
    curves: pd.DataFrame, *, seed: int = 42, pair: tuple[str, str] = ("price", "price_flow")
) -> dict:
    """Compare aligned daily NAV columns, including a shared initial valuation.

    All returns and positive drawdown magnitudes are fractions (0.01 equals 1%).
    Sharpe uses zero risk-free return and 252 sessions. Annualized return uses
    geometric compounding and requires at least 252 observed returns. Calendar
    years include the return from the prior year-end to the first session.
    The increment is 252 times the arithmetic mean of price_flow minus price
    daily returns. The 95% moving-block percentile interval uses 3,000 draws
    of 20-session blocks and is omitted for fewer than 40 observed returns.
    Override pair=(reference, variant) to measure variant minus reference.
    """
    if curves.empty or len(set(pair)) != 2 or not set(pair).issubset(curves.columns):
        raise ValueError(f"Expected nonempty daily curves for {pair}")
    dates = curves.index
    if (
        not isinstance(dates, pd.DatetimeIndex)
        or dates.hasnans
        or not dates.is_monotonic_increasing
    ):
        raise ValueError("Expected chronological trading dates")
    if not dates.normalize().is_unique or not curves.columns.is_unique:
        raise ValueError("Expected unique trading days and unique curve names")
    if not all(isinstance(c, str) for c in curves.columns):
        raise ValueError("Curve names must be strings")
    nav = curves.astype(float)
    if not np.isfinite(nav.to_numpy()).all() or (nav <= 0).any().any():
        raise ValueError("NAV values must be positive, finite and aligned across all curves")

    returns = nav.pct_change(fill_method=None).iloc[1:]
    years = (1 + returns).groupby(returns.index.year).prod() - 1
    gap = returns[pair[1]] - returns[pair[0]]
    return {
        "metrics": {name: _metrics(nav[name], returns[name]) for name in nav},
        "years": {str(year): row.to_dict() for year, row in years.iterrows()},
        "increment": _increment(gap.to_numpy(), seed),
    }


def pool_benchmark(panel: pd.DataFrame, scores: pd.DataFrame) -> pd.Series:
    """Gross same-pool NAV. Rebalance at the next open, let weights drift in between.

    This reference ignores fees, trading restrictions and integer lot sizes.
    Existing positions earn the overnight return before the new weights take effect.
    """
    if scores.empty or scores.duplicated(["date", "symbol"]).any():
        raise ValueError("Expected nonempty, unique signal rows")
    bars = panel.loc[panel.date >= scores.date.min()].set_index(["date", "symbol"])
    opening = (bars.open * bars.adj_factor).unstack().sort_index()
    closing = (bars.close * bars.adj_factor).unstack().reindex_like(opening)
    eligible = bars.eligible.reindex(pd.MultiIndex.from_frame(scores[["date", "symbol"]]))
    if eligible.isna().any():
        raise ValueError("Score date or symbol missing from panel")
    signals = scores.loc[eligible.to_numpy(dtype=bool)].groupby("date").symbol.agg(list)
    if len(signals) != scores.date.nunique():
        raise ValueError("No eligible scored symbols on a signal date")
    nav = pd.Series(1.0, index=opening.index, name="pool_equal")
    shares = None
    for i in range(1, len(nav)):
        prev = nav.index[i - 1]
        if prev in signals.index:
            prices = opening.iloc[i]
            wealth = 1.0 if shares is None else prices.loc[shares.index].dot(shares)
            members = signals.at[prev]
            shares = wealth / len(members) / prices.loc[members]
        nav.iloc[i] = closing.iloc[i].loc[shares.index].dot(shares)
    if not np.isfinite(nav).all():
        raise ValueError("Missing valuation in the benchmark holding period")
    return nav
