from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ashare_flow.config import Config
from ashare_flow.data import make_demo
from ashare_flow.diagnostics import block_interval
from ashare_flow.factor_blocks import BLOCKS, add_blocks
from ashare_flow.factor_study import prediction_report, screen, weekly_metrics
from ashare_flow.features import build_features
from ashare_flow.model import label_panel, walk_forward


def test_forecast_metrics_use_complete_weeks_and_symbol_tiebreaks():
    dates = pd.bdate_range("2025-01-06", periods=3)
    scores = pd.DataFrame(
        {
            "date": dates[:2].repeat(3),
            "symbol": list("BACBAC"),
            "score": [1, 1, -1, 1, 2, -1],
        }
    )
    labels = scores.drop(columns="score").assign(
        target=[-0.01, 0.03, -0.02, -0.2, np.nan, 0.2], label_end=dates[1]
    )
    weekly = weekly_metrics(scores, labels, 1)
    assert weekly.index.tolist() == [dates[0]]
    row = weekly.iloc[0]
    assert row.top_hit == 1 and row.top_excess == pytest.approx(0.03)
    assert row.direction_accuracy == pytest.approx(2 / 3)
    assert row.rank_ic == pytest.approx(np.sqrt(3) / 2)
    labels["label_end"] = dates[2]
    with pytest.raises(ValueError, match="No complete"):
        weekly_metrics(scores, labels, 1)


def test_rolling_training_keeps_pool_and_ignores_other_blocks():
    cfg = Config(train_days=40, refit_weeks=3)
    panel = make_demo(115, 9)
    days = pd.DatetimeIndex(panel.date.unique()).sort_values()
    market = pd.Series(100 + np.sin(np.arange(len(days))), index=days)
    frame = label_panel(add_blocks(build_features(panel), market), 5)
    baseline = walk_forward(frame, cfg, True)
    trial = walk_forward(frame, cfg, True, block="F3")
    pd.testing.assert_frame_equal(trial.drop(columns="score"), baseline.drop(columns="score"))
    cutoff = trial.date.unique()[3]
    other = frame.copy()
    other[BLOCKS["F4"]] = 123.0
    other.loc[other.date > cutoff, BLOCKS["F3"]] = 1000
    other.loc[other.label_end > cutoff, "target"] = 999
    changed = walk_forward(other, cfg, True, block="F3")
    pd.testing.assert_frame_equal(trial[trial.date <= cutoff], changed[changed.date <= cutoff])
    with pytest.raises(ValueError, match="Flow persistence"):
        walk_forward(frame, cfg, False, block="F1")
    with pytest.raises(ValueError, match="single registered"):
        walk_forward(frame, cfg, True, block="target")


def test_paired_weeks_and_confidence_interval():
    control = pd.DataFrame({"rank_ic": np.linspace(-0.3, 0.2, 15)})
    trial = control + 0.01
    stats = prediction_report(trial, control, 42)
    assert stats["ic_delta_ci"] == pytest.approx([0.01, 0.01])
    assert stats["ic_delta"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="Unmatched"):
        prediction_report(trial.iloc[1:], control, 42)
    with pytest.raises(ValueError, match="two complete blocks"):
        block_interval(np.ones(7), 42, block=4)


def test_joint_screen_is_strict_in_both_periods_and_cost_scenarios():
    base = {
        "prediction": {"rank_ic": 0.01, "top_hit": 0.51},
        "base": {"net_return": -0.1, "max_drawdown": 0.2},
        "double_slippage": {"net_return": -0.12, "max_drawdown": 0.21},
    }
    good = {
        "prediction": {"rank_ic": 0.02, "top_hit": 0.52},
        "base": {"net_return": 0.01, "max_drawdown": 0.2},
        "double_slippage": {"net_return": -0.1, "max_drawdown": 0.21},
    }
    blocks = {"F0": base, **{name: deepcopy(good) for name in BLOCKS}}
    report = {
        window: {"arms": {"price_flow": {"blocks": deepcopy(blocks)}}}
        for window in ("original", "earlier")
    }
    back = report["earlier"]["arms"]["price_flow"]["blocks"]
    back["F1"]["double_slippage"]["max_drawdown"] = 0.30
    back["F2"]["prediction"]["top_hit"] = 0.51
    report["original"]["arms"]["price_flow"]["blocks"]["F3"]["base"]["net_return"] = -0.12
    assert [k for k, v in screen(report).items() if v["retain"]] == ["F4"]
