from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ashare_flow.config import Config
from ashare_flow.data import make_demo
from ashare_flow.factor_study import forecasts, screen
from ashare_flow.features import build_features
from ashare_flow.model import label_panel, walk_forward
from ashare_flow.objectives import OBJECTIVES, fit_objective, rank_ensemble, relevance


def daily_groups():
    dates = pd.bdate_range("2024-01-05", periods=2)
    return pd.DataFrame(
        {
            "date": dates.repeat([11, 5]),
            "symbol": list("ABCDEFGHIJKABCDE"),
            "target": [3, 2, 2, 1, 0, -1, -2, -3, -4, -5, -6, 0, 1, 2, 3, 4],
            "x": np.arange(16),
        }
    ).set_index("date")


def test_grades_are_daily_with_upward_rounding_and_symbol_ties():
    data = daily_groups()
    assert relevance(data).tolist() == [3, 3, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 3]
    with pytest.raises(ValueError, match="chronological"):
        relevance(data.iloc[::-1])
    mixed = data.iloc[[1, 0, *range(2, 16)]]
    with pytest.raises(ValueError, match="symbols"):
        relevance(mixed)


def test_training_groups_and_weights(monkeypatch):
    class Capture:
        def __init__(self, **params):
            self.params = params

        def fit(self, x, y, **kwargs):
            self.y = np.asarray(y)
            self.kwargs = kwargs
            return self

    data = daily_groups()
    for cls in ["LGBMRanker", "LGBMRegressor", "LGBMClassifier"]:
        monkeypatch.setattr("ashare_flow.objectives." + cls, Capture)
    base, classifier, ranker, weighted = [
        fit_objective(data, ["x"], Config(), m) for m in OBJECTIVES
    ]
    assert ranker.kwargs["group"].tolist() == [11, 5]
    assert ranker.params["lambdarank_truncation_level"] == 33
    assert ranker.params["label_gain"] == [0, 1, 3, 7]
    np.testing.assert_array_equal(classifier.y, ranker.y == 3)
    np.testing.assert_array_equal(base.y, weighted.y)
    w = weighted.kwargs["sample_weight"]
    assert w.mean() == pytest.approx(1)
    np.testing.assert_allclose(w[classifier.y == 1], 3 * w.min())


def test_ensemble_averages_within_date_and_rejects_misaligned_rows():
    data = daily_groups().reset_index().rename(columns={"target": "score"})
    data["trained_through"] = data.date
    tables = {m: data.copy() for m in OBJECTIVES}
    tables["M1"]["score"] *= -100
    blended = rank_ensemble(tables)
    assert blended.score.iloc[0] == pytest.approx((3 + 1 / 11) / 4)
    assert blended.score.iloc[1] == blended.score.iloc[2]
    assert blended.score.iloc[-1] == pytest.approx(0.8)
    tables["M2"].loc[0, "trained_through"] = pd.Timestamp("2024-01-01")
    with pytest.raises(ValueError, match="Mismatched"):
        rank_ensemble(tables)


def test_all_methods_ignore_unmatured_labels_and_future_features():
    cfg = Config(train_days=40, refit_weeks=3, top_k=3)
    frame = label_panel(build_features(make_demo(112, 12)), cfg.horizon)
    models = dict(forecasts(frame, cfg, True, frame.date.min(), True))
    assert list(models) == [*OBJECTIVES, "M4"]
    assert models["M1"].score.between(0, 1).all()
    pd.testing.assert_frame_equal(models["M0"], walk_forward(frame, cfg, True), check_exact=True)
    cutoff = models["M0"].date.unique()[3]
    changed = frame.copy()
    changed.loc[changed.label_end > cutoff, "target"] *= -100
    changed.loc[changed.date > cutoff, "ret_1d"] = 100.0
    for name, scores in forecasts(changed, cfg, True, frame.date.min(), True):
        prior = models[name]
        pd.testing.assert_frame_equal(
            prior[prior.date <= cutoff], scores[scores.date <= cutoff], check_exact=True
        )
    with pytest.raises(ValueError, match="fitted objective"):
        walk_forward(frame, cfg, True, objective="M4")


def test_screen_uses_head_quality_and_both_slippages_in_both_windows():
    models = {}
    for name in [*OBJECTIVES, "M4"]:
        delta = 0 if name == "M0" else 0.01
        models[name] = {
            "prediction": {"top_excess": delta, "ndcg_at_k": 0.2 + delta},
            "base": {"net_return": delta, "max_drawdown": 0.2},
            "double_slippage": {"net_return": delta, "max_drawdown": 0.2},
        }
    report = {
        w: {"arms": {"price_flow": {"models": deepcopy(models)}}} for w in ["earlier", "original"]
    }
    earlier = report["earlier"]["arms"]["price_flow"]["models"]
    earlier["M1"]["prediction"]["ndcg_at_k"] = 0.2
    earlier["M2"]["double_slippage"]["net_return"] = 0
    report["original"]["arms"]["price_flow"]["models"]["M3"]["base"]["max_drawdown"] = 0.30
    assert [m for m, s in screen(report, objectives=True).items() if s["retain"]] == ["M4"]
