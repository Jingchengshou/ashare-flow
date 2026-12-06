"""Point-in-time cross-sectional targets and calendar-based walk-forward scores."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .config import Config
from .factor_blocks import BLOCKS
from .features import BASE_FEATURES, FLOW_FEATURES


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
    frame: pd.DataFrame, cfg: Config, with_flow: bool, *, block: str = "F0"
) -> pd.DataFrame:
    """Re-fit on mature daily labels only. Predict on each week's last session."""
    if block != "F0" and block not in BLOCKS:
        raise ValueError("Expected a single registered feature block or F0")
    if block == "F1" and not with_flow:
        raise ValueError("Flow persistence requires the price-plus-flow model")
    cols = BASE_FEATURES + (FLOW_FEATURES if with_flow else []) + BLOCKS.get(block, [])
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
            model = LGBMRegressor(
                n_estimators=60,
                learning_rate=0.045,
                num_leaves=9,
                min_child_samples=40,
                reg_lambda=10,
                random_state=cfg.seed,
                n_jobs=1,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            model.fit(train[cols], train.target)
            trained_through = train.label_end.max()
        result = today[["symbol"]].copy()
        result["score"] = model.predict(today[cols])
        result["trained_through"] = trained_through
        predictions.append(result.reset_index())
    if not predictions:
        raise ValueError(
            "Insufficient history. Allow warm-up, training, label horizon and a new week."
        )
    return pd.concat(predictions, ignore_index=True)
