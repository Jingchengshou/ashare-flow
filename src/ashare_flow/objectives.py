"""Alternative LightGBM training objectives and an untrained rank ensemble."""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker, LGBMRegressor

OBJECTIVES = ("M0", "M1", "M2", "M3")


def relevance(train, *, ascending=False):
    """Label within each date. Rows must already be sorted by date, then symbol."""
    if not train.index.is_monotonic_increasing or not train.target.notna().all():
        raise ValueError("Expected chronological groups of mature outcomes")
    if not pd.MultiIndex.from_arrays([train.index, train.symbol]).is_monotonic_increasing:
        raise ValueError("Expected ascending symbols within each date")
    groups = train.target.groupby(level=0, sort=False)
    rank = groups.rank(ascending=ascending, method="first").to_numpy()
    n = groups.transform("size").to_numpy()
    return sum((rank <= (n + divisor - 1) // divisor).astype(np.int32) for divisor in (10, 5, 2))


def fit_objective(train, cols, cfg, objective):
    params = {
        "n_estimators": 60,
        "learning_rate": 0.045,
        "num_leaves": 9,
        "min_child_samples": 40,
        "reg_lambda": 10,
        "random_state": cfg.seed,
        "n_jobs": 1,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    x = train[cols]
    if objective == "M0":
        return LGBMRegressor(**params).fit(x, train.target)
    grade = relevance(train, ascending=objective == "downside")
    top = grade == 3
    if objective in ("M1", "downside"):
        return LGBMClassifier(**params).fit(x, top.astype(np.int32))
    if objective == "M2":
        sizes = train.groupby(level=0, sort=False).size().to_numpy()
        return LGBMRanker(
            **params,
            objective="lambdarank",
            label_gain=[0, 1, 3, 7],
            lambdarank_truncation_level=cfg.top_k + 3,
        ).fit(x, grade, group=sizes, eval_at=(cfg.top_k,))
    if objective == "M3":
        weights = np.where(top, 3.0, 1.0)
        return LGBMRegressor(**params).fit(x, train.target, sample_weight=weights / weights.mean())
    raise ValueError("Unknown training objective")


def rank_ensemble(predictions):
    """Average same-session percentiles after checking candidate and training alignment."""
    if set(predictions) != set(OBJECTIVES):
        raise ValueError("M4 requires exactly M0 through M3")
    result = predictions["M0"].copy()
    keys = ["date", "symbol", "trained_through"]
    if result.empty or result.duplicated(["date", "symbol"]).any():
        raise ValueError("Expected unique nonempty predictions")
    ranks = []
    for name in OBJECTIVES:
        table = predictions[name]
        if not result[keys].equals(table[keys]) or not np.isfinite(table.score).all():
            raise ValueError("Mismatched or non-finite ensemble inputs")
        ranks.append(table.groupby("date").score.rank(method="average", pct=True).to_numpy())
    result["score"] = np.mean(ranks, axis=0)
    return result
