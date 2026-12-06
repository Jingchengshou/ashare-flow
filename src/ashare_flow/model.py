"""Point-in-time cross-sectional targets and calendar-based walk-forward scores."""

import numpy as np
import pandas as pd

from .config import Config
from .factor_blocks import BLOCKS
from .features import BASE_FEATURES, FLOW_FEATURES
from .objectives import OBJECTIVES, fit_objective
from .sector_blocks import SECTORS


def label_panel(features: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return from next open to the open h sessions later, relative to today's pool."""
    df = features.sort_values(["date", "symbol"], ignore_index=True).copy()
    adj = (df.open * df.adj_factor).groupby(df.symbol, sort=False)
    forward = adj.shift(-1 - horizon) / adj.shift(-1) - 1
    df["label_end"] = df.groupby("symbol", sort=False).date.shift(-1 - horizon)
    pool = forward.where(df.eligible)
    df["target"] = pool - pool.groupby(df.date).transform("mean")
    return df


def walk_forward(
    frame: pd.DataFrame, cfg: Config, with_flow: bool, *, block: str = "F0", objective: str = "M0"
) -> pd.DataFrame:
    """Re-fit on mature daily labels only. Predict on each week's last session."""
    if objective not in (*OBJECTIVES, "downside"):
        raise ValueError("Choose a fitted objective from M0 through M3 or downside")
    if block not in ("F0", "S0") and block not in BLOCKS and block not in SECTORS:
        raise ValueError("Expected a single registered feature block or baseline")
    if block in ("F1", "S2", "S3", "S4") and not with_flow:
        raise ValueError(
            "Flow persistence and sector flow signals require the price-plus-flow model"
        )
    cols = (
        BASE_FEATURES
        + (FLOW_FEATURES if with_flow else [])
        + BLOCKS.get(block, SECTORS.get(block, []))
    )
    dates = pd.DatetimeIndex(frame.date.unique()).sort_values()
    weeks = dates.to_period("W-FRI")
    signals = np.flatnonzero(weeks[:-1] != weeks[1:])
    pool = frame.loc[frame.eligible & frame[BASE_FEATURES].notna().all(axis=1)]
    pool = pool.sort_values(["date", "symbol"]).set_index("date")
    predictions = []
    model = None
    for i in signals:
        # A sample at j matures on j + 1 + horizon, including that morning's open.
        last = i - cfg.horizon - 1
        first = last - cfg.train_days + 1
        if first < 20:
            continue
        date = dates[i]
        today = pool.loc[date:date]
        if today.empty:
            raise ValueError(f"No eligible symbols at {date.date()}")
        if len(predictions) % cfg.refit_weeks == 0:
            train = pool.loc[dates[first] : dates[last]]
            train = train.loc[train.label_end.le(date) & train.target.notna()]
            if len(train) < 40 or train.symbol.nunique() < 2:
                raise ValueError("Training window needs more data or more eligible symbols")
            if with_flow and train.flow_1d.isna().all():
                raise ValueError("Flow ablation requires historical large-order observations")
            model = fit_objective(train, cols, cfg, objective)
            trained_through = train.label_end.max()
        result = today[["symbol"]].copy()
        result["score"] = (
            model.predict_proba(today[cols])[:, 1]
            if objective in ("M1", "downside")
            else model.predict(today[cols])
        )
        result["trained_through"] = trained_through
        predictions.append(result.reset_index())
    if not predictions:
        raise ValueError(
            "Insufficient history. Allow warm-up, training, label horizon and a new week."
        )
    return pd.concat(predictions, ignore_index=True)
