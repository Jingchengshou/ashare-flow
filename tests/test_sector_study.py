from copy import deepcopy

import pandas as pd
import pytest

from ashare_flow.config import Config
from ashare_flow.data import make_demo
from ashare_flow.factor_study import evaluate_forecasts
from ashare_flow.features import build_features
from ashare_flow.model import label_panel, walk_forward
from ashare_flow.sector_blocks import SECTORS, add_sectors
from ashare_flow.sector_study import screen, sector_forecasts, sector_metrics


def test_concentration_ignores_unmatured_week_and_breaks_ties_by_symbol():
    days = pd.bdate_range("2024-01-03", periods=2)
    scores = pd.DataFrame(
        {"date": days.repeat(4), "symbol": list("ABCD") * 2, "score": [4, 3, 2, 2] * 2}
    )
    data = scores.assign(
        target=[0.1, 0.2, 0.3, 0.4] * 2,
        industry=["a", "b", "a", "b"] * 2,
        label_end=[days[1]] * 4 + [pd.NaT] * 4,
    )
    row = sector_metrics(scores.iloc[::-1], data, 3)
    assert row.index.tolist() == [days[0]]
    assert row.iloc[0].max_sector_share == pytest.approx(2 / 3)
    assert row.iloc[0].sector_hhi == pytest.approx(5 / 9)


def test_sector_scores_preserve_universe_and_ignore_future_data():
    cfg = Config(train_days=40, refit_weeks=2, top_k=4)
    panel = make_demo(117, 18)
    frame = label_panel(add_sectors(build_features(panel)), cfg.horizon)
    baseline = walk_forward(frame, cfg, True)
    start = baseline.date.min()
    variants = dict(sector_forecasts(frame, cfg, True, start))
    assert list(variants) == ["S0", *SECTORS]
    pd.testing.assert_frame_equal(variants["S0"], baseline, check_exact=True)
    assert [k for k, _ in sector_forecasts(frame, cfg, False, start)] == ["S0", "S1"]
    for k in ("S2", "S3", "S4"):
        with pytest.raises(ValueError, match="price-plus-flow"):
            walk_forward(frame, cfg, False, block=k)
    cutoff = baseline.date.unique()[3]
    late = panel.date > cutoff
    panel.loc[late, "industry"] = "changed"
    panel.loc[late, "buy_lg_amount"] *= 7
    panel.loc[late, "open"] *= 1.25
    revised = label_panel(add_sectors(build_features(panel)), cfg.horizon)
    for k, new in sector_forecasts(revised, cfg, True, start):
        original = variants[k]
        pd.testing.assert_frame_equal(
            original.drop(columns="score"), baseline.drop(columns="score")
        )
        pd.testing.assert_frame_equal(
            original[original.date <= cutoff], new[new.date <= cutoff], check_exact=True
        )


def test_holdout_replay_requires_matched_universes(tmp_path):
    cfg = Config(train_days=40, top_k=3)
    panel = make_demo(111, 15)
    frame = label_panel(add_sectors(build_features(panel)), cfg.horizon)
    base = walk_forward(frame, cfg, False)

    def run(stream):
        return evaluate_forecasts(
            panel,
            frame,
            None,
            cfg,
            "price",
            "holdout",
            tmp_path,
            stream,
            control_name="S0",
            metric_fn=sector_metrics,
            blocks=SECTORS,
        )

    with pytest.raises(ValueError, match="starting with the control"):
        run([("S1", base)])
    with pytest.raises(ValueError, match="Candidate set"):
        run([("S0", base), ("S1", base.iloc[1:])])


def test_screen_requires_independent_confirmation_and_both_costs():
    ref = {
        "prediction": {"top_excess": 0.0},
        "base": {"net_return": 0.0, "max_drawdown": 0.2},
        "double_slippage": {"net_return": 0.0, "max_drawdown": 0.2},
    }
    models = {"S0": ref}
    for k in SECTORS:
        models[k] = {
            "prediction": {"top_excess": 0.001},
            "base": {"net_return": 0.02, "max_drawdown": 0.2},
            "double_slippage": {"net_return": 0.01, "max_drawdown": 0.2},
        }
    report = {
        w: {"arms": {"price_flow": {"blocks": deepcopy(models)}}}
        for w in ("earlier", "original", "holdout")
    }
    report["earlier"]["arms"]["price_flow"]["blocks"]["S1"]["prediction"]["top_excess"] = 0
    extra = report["holdout"]["arms"]["price_flow"]["blocks"]
    extra["S2"]["double_slippage"]["net_return"] = 0
    extra["S3"]["base"]["max_drawdown"] = 0.30
    status = screen(report)
    assert status["S1"]["holdout"] and not status["S1"]["development"]
    assert status["S2"]["development"] and not status["S2"]["holdout"]
    assert [k for k, v in status.items() if v["retain"]] == ["S4"]


def test_industry_decomposition_uses_complete_pool_and_preserves_sum():
    from ashare_flow.sector_attribution import attribution

    day = pd.Timestamp("2024-01-02")
    scores = pd.DataFrame({"date": day, "symbol": list("ABCD"), "score": [4, 2, 3, 1]})
    frame = scores.assign(
        target=[0.1, 0.0, -0.04, -0.06], industry=["a", "a", "b", "b"], label_end=day
    )
    result, counts = attribution(scores, frame, 2)
    assert counts == {"a": 1, "b": 1}
    assert result["sector_bp"] == pytest.approx(0)
    assert result["within_bp"] == pytest.approx(300)
    assert result["total_bp"] == pytest.approx(300)
    assert result["weeks_at_least_half_one_sector"] == 1
