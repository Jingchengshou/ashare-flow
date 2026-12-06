import numpy as np
import pandas as pd
import pytest

from ashare_flow.config import Config
from ashare_flow.diagnostics import block_interval
from ashare_flow.signal_horizon import horizon_report


@pytest.fixture
def sample():
    dates = pd.bdate_range("2024-01-05", periods=14).delete(3)
    rows = pd.MultiIndex.from_product([dates, list("ABCD")], names=["date", "symbol"])
    panel = rows.to_frame(index=False).assign(open=10.0, adj_factor=1.0, eligible=True)
    # D has no score and must not enter the equal-weight reference.
    for i, prices in [
        (0, [11, 9, 15, 10]),
        (2, [11, 10, 9, 100]),
        (6, [6, 11, 9, 50]),
        (11, [6.6, 9.9, 10.8, 80]),
    ]:
        panel.loc[panel.date == dates[i], "open"] = prices
    panel.loc[(panel.symbol == "A") & (panel.date >= dates[6]), "adj_factor"] = 2
    # Membership and tradability after the signal must not alter the original pool.
    panel.loc[(panel.symbol == "C") & (panel.date > dates[0]), "eligible"] = False
    panel["can_buy"] = panel["can_sell"] = panel.eligible
    scores = pd.DataFrame(
        {"date": dates[[0, 2]].repeat(3), "symbol": list("BACBAC"), "score": [2, 2, 1, 1, 2, 0]}
    )
    return panel, scores


def test_common_calendar_adjustments_ties_and_tail_compounding(sample):
    panel, scores = sample
    weekly, metrics = horizon_report(panel.sample(frac=1, random_state=3), scores, Config(top_k=1))
    assert weekly.index.tolist() == [scores.date.iloc[0]]
    assert weekly.index.name == "date"
    assert set(metrics) == {"1d", "5d", "10d", "tail5d"}
    expected = {
        "1d": [0.1, 0, -0.1],
        "5d": [0.2, 0.1, -0.1],
        "10d": [0.32, -0.01, 0.08],
        "tail5d": [0.1, -0.1, 0.2],
    }
    for horizon, returns in expected.items():
        result = metrics[horizon]
        assert result["weeks"] == 1
        assert result["top_excess"] == pytest.approx(returns[0] - np.mean(returns))
        ic = pd.Series([2, 2, 1]).rank().corr(pd.Series(returns).rank())
        assert result["rank_ic"] == pytest.approx(ic)
        assert result["rank_ic_ci"] is None and result["top_excess_ci"] is None
        assert weekly[horizon + "_rank_ic"].iloc[0] == result["rank_ic"]
        assert weekly[horizon + "_top_excess"].iloc[0] == result["top_excess"]


def test_multiple_weeks_use_equal_weights_and_four_week_blocks():
    cfg = Config(top_k=2, seed=7)
    dates = pd.bdate_range("2025-01-01", periods=60)
    keys = pd.MultiIndex.from_product([dates, list("ABCDE")], names=["date", "symbol"])
    rng = np.random.default_rng(0)
    panel = keys.to_frame(index=False).assign(open=rng.uniform(9, 11, len(keys)), adj_factor=1.0)
    scores = panel.loc[panel.date.isin(dates[::5]), ["date", "symbol"]].copy()
    scores["score"] = rng.normal(size=len(scores))
    weekly, metrics = horizon_report(panel, scores, cfg)
    assert len(weekly) == 10
    for name, stats in metrics.items():
        for field in ("rank_ic", "top_excess"):
            vals = weekly[name + "_" + field].to_numpy()
            assert stats[field] == pytest.approx(vals.mean())
            assert stats[field + "_ci"] == pytest.approx(block_interval(vals, 7, block=4))


def test_missing_prices_cannot_silently_change_candidates(sample):
    panel, scores = sample
    dates = panel.date.unique()
    damaged = panel.loc[~((panel.date == dates[6]) & (panel.symbol == "C"))]
    with pytest.raises(ValueError, match="adjusted open"):
        horizon_report(damaged, scores, Config(top_k=1))
    with pytest.raises(ValueError, match="complete"):
        horizon_report(panel[panel.date < dates[11]], scores, Config(top_k=1))
    with pytest.raises(ValueError, match="unique"):
        horizon_report(panel, pd.concat([scores, scores]), Config(top_k=1))
