"""Matched weekly horizon diagnostics for frozen cross-sectional forecasts."""

import numpy as np
import pandas as pd

from .config import Config
from .diagnostics import block_interval

HORIZONS = {"1d": (1, 2), "5d": (1, 6), "10d": (1, 11), "tail5d": (6, 11)}


def horizon_report(panel: pd.DataFrame, scores: pd.DataFrame, cfg: Config):
    """Use common signal dates, all scored names and adjusted exchange-session opens.

    The input panel carries suspended securities at their previously observed valuation.
    Future trading permissions and changes in index membership never filter a signal.
    """
    if scores.empty or scores.duplicated(["date", "symbol"]).any():
        raise ValueError("Expected nonempty, unique score rows")
    if not np.isfinite(scores.score).all():
        raise ValueError("Expected finite scores")
    opening = (
        (panel.open * panel.adj_factor)
        .set_axis(pd.MultiIndex.from_frame(panel[["date", "symbol"]]))
        .unstack("symbol")
        .sort_index()
    )
    ordered = scores.sort_values(["date", "score", "symbol"], ascending=[True, False, True])
    sessions = opening.index.get_indexer(ordered.date)
    symbols = opening.columns.get_indexer(ordered.symbol)
    if (sessions < 0).any() or (symbols < 0).any():
        raise ValueError("Score date or symbol missing from the panel")
    complete = sessions + 11 < len(opening)
    sample = ordered.loc[complete].reset_index(drop=True)
    if sample.empty or sample.groupby("date").size().min() < cfg.top_k:
        raise ValueError("Need complete ten-day observations with at least top_k candidates")

    prices = opening.to_numpy()
    opens = {
        offset: prices[sessions[complete] + offset, symbols[complete]] for offset in (1, 2, 6, 11)
    }
    if any(not np.isfinite(values).all() or (values <= 0).any() for values in opens.values()):
        raise ValueError("Missing or invalid adjusted open for a scored candidate")
    returns = pd.DataFrame(
        {h: opens[end] / opens[start] - 1 for h, (start, end) in HORIZONS.items()}
    )
    day = sample.date
    top = sample.groupby("date").cumcount() < cfg.top_k
    excess = returns.loc[top].groupby(day).mean() - returns.groupby(day).mean()

    # Average tied ranks, then evaluate each week's Spearman correlation by column.
    ranks = returns.assign(score=sample.score).groupby(day).rank()
    centered = ranks - ranks.groupby(day).transform("mean")
    forecast = centered.pop("score")
    products = centered.mul(forecast, axis=0).groupby(day).sum()
    norms = np.sqrt(
        centered.pow(2).groupby(day).sum().mul(forecast.pow(2).groupby(day).sum(), axis=0)
    )
    ic = products / norms.where(norms > 0)

    weekly = pd.concat([ic.add_suffix("_rank_ic"), excess.add_suffix("_top_excess")], axis=1)
    metrics = {}
    for name in HORIZONS:
        stats = {"weeks": len(weekly)}
        for field in ("rank_ic", "top_excess"):
            values = weekly[f"{name}_{field}"].to_numpy()
            defined = np.isfinite(values).all()
            stats[field] = float(values.mean()) if defined else None
            stats[field + "_ci"] = (
                block_interval(values, cfg.seed, block=4).tolist()
                if defined and len(values) >= 8
                else None
            )
        metrics[name] = stats
    return weekly, metrics
