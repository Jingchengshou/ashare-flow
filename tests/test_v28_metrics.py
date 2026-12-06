"""Registered V2.8 pairing and exposure metrics with small software fixtures."""

import json

import numpy as np
import pandas as pd
import pytest

from ashare_flow.diagnostics import block_interval
from ashare_flow.v28_metrics import (
    book_metrics,
    daily_pair,
    exposure_benchmark,
    training_gate,
    weekly_pair,
)


def _ledger(dates, returns):
    equity = 1_000_000 * np.r_[1, np.cumprod(1 + np.asarray(returns))]
    return pd.DataFrame({"date": dates, "equity": equity})


def _daily_inputs():
    dates = pd.bdate_range("2020-11-30", periods=260)
    n = len(dates) - 1
    reference = np.resize([0.002, -0.001, 0.001], n)
    increments = np.array(
        [np.resize([0.002, -0.003, 0.001, phase / 1000], n) for phase in range(4)]
    )
    pairs = {
        phase: {
            126: _ledger(dates, reference),
            252: _ledger(dates, reference + increments[phase]),
        }
        for phase in range(4)
    }
    return dates, reference, increments, pairs


def test_daily_pair_bootstraps_dates_after_averaging_and_preserves_year_boundary():
    dates, reference, increments, pairs = _daily_inputs()
    daily, report = daily_pair(pairs)
    expected = increments.mean(axis=0)
    np.testing.assert_allclose(daily.joint_delta, expected, atol=1e-14)
    assert report["observations"] == len(dates) - 1
    assert report["mean"] == pytest.approx(expected.mean())
    for size in (20, 40):
        expected_ci = block_interval(expected, 42, block=size)
        assert report["blocks"][str(size)]["ci_95"] == pytest.approx(expected_ci)
        assert report["annualized"]["blocks"][str(size)]["ci_95"] == pytest.approx(
            252 * expected_ci
        )
    subject = report["phase_metrics"]["3"]
    group = dates[1:].year == 2021
    expected_year_diff = np.prod(1 + reference[group] + increments[3][group]) - np.prod(
        1 + reference[group]
    )
    assert subject["yearly_net_difference"]["2021"] == pytest.approx(expected_year_diff)
    assert subject["annualized_difference"] is not None


def test_daily_pair_rejects_misaligned_sessions_and_phases():
    _, _, _, pairs = _daily_inputs()
    pairs[2][252] = pairs[2][252].drop(5)
    with pytest.raises(ValueError, match="identical trading calendar"):
        daily_pair(pairs)
    pairs.pop(1)
    with pytest.raises(ValueError, match="four registered phases"):
        daily_pair(pairs)


def test_market_reference_shifts_exposure_and_rejects_missing_close():
    dates = pd.bdate_range("2022-01-05", periods=4)
    ledger = _ledger(dates, [0.01, 0.02, 0.03]).assign(exposure=[0.0, 0.25, 0.75, 0.02])
    close = pd.Series([100.0, 110.0, 99.0, 108.9], index=dates)
    benchmark = exposure_benchmark(ledger, close)
    np.testing.assert_allclose(benchmark.market_return.iloc[1:], [0.10, -0.10, 0.10])
    np.testing.assert_allclose(benchmark.matched_return.iloc[1:], [0, -0.025, 0.075])
    np.testing.assert_allclose(benchmark.matched_nav, [1.0, 1.0, 0.975, 0.975 * 1.075])
    with pytest.raises(ValueError, match="incomplete"):
        exposure_benchmark(ledger, close.drop(dates[2]))


def test_book_goal_and_risk_days_use_the_full_scenario():
    dates = pd.bdate_range("2021-10-04", periods=260)
    n = len(dates)
    daily = _ledger(dates, np.resize([0.002, 0.0006], n - 1)).assign(
        exposure=np.linspace(0, 0.9, n),
        cap=[1.0] * 110 + [0.20] * 120 + [0.0] * 30,
        halted=[False] * 230 + [True] * 30,
    )
    orders = pd.DataFrame(
        {"date": dates[1:2], "symbol": ["A"], "quantity": [100], "price": [10.01], "fee": [5.02]}
    )
    panel = pd.DataFrame({"date": dates[1:2], "symbol": ["A"], "open": [10.0]})
    close = pd.Series(np.arange(n) + 6000.0, index=dates)
    summary = book_metrics(daily, orders, panel, close)
    assert summary["research_target"]
    assert summary["risk_days"] == {"0": 30, "0.2": 120, "1": 110}
    assert summary["first_halted"] == str(dates[230].date())
    assert summary["cost_cny"] == pytest.approx(6.02)
    assert summary["benchmark"]["net_return"] > summary["exposure_matched"]["net_return"]


def _weekly_inputs():
    dates = pd.date_range("2021-07-02", periods=18, freq="W-FRI")
    keys = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "symbol"])
    labels = keys.to_frame(index=False)
    labels["target_h5"] = np.tile([-0.03, 0.0, 0.03], len(dates))
    labels["label_end_h5"] = labels.date + pd.Timedelta(days=7)
    scores = {
        phase: {
            126: keys.to_frame(index=False).assign(score=np.tile([3, 2, 1], len(dates))),
            252: keys.to_frame(index=False).assign(score=np.tile([1, 2, 3], len(dates))),
        }
        for phase in range(4)
    }
    return dates, labels, scores


def test_weekly_pair_discards_cutoff_tail_and_keeps_internal_maturity_gap():
    dates, labels, scores = _weekly_inputs()
    weekly, report = weekly_pair(scores, labels, as_of=dates[-1], k=2)
    assert report["signal_weeks"] == len(dates)
    assert report["complete_weeks"] == len(dates) - 1
    assert weekly.index[-1] == dates[-2]
    assert report["rank_ic"]["mean"] == pytest.approx(2)
    assert report["top_excess"]["mean_126"] == pytest.approx(-0.015)
    assert report["top_excess"]["mean_252"] == pytest.approx(0.015)
    assert report["top_excess"]["blocks"]["8"]["ci_95"] == pytest.approx([0.03, 0.03])

    labels.loc[labels.date.eq(dates[7]) & labels.symbol.eq("A"), "target_h5"] = np.nan
    _, gap = weekly_pair(scores, labels, as_of=dates[-1], k=2)
    assert gap["top_excess"]["observations"] == len(dates) - 2
    assert gap["top_excess"]["scheduled_observations"] == len(dates) - 1
    assert gap["top_excess"]["blocks"]["4"] is None


def test_weekly_pair_requires_identical_pool_and_mature_training():
    dates, labels, scores = _weekly_inputs()
    table = scores[0][126]
    scores[0][126] = table.drop(3)
    with pytest.raises(ValueError, match="same date-symbol pool"):
        weekly_pair(scores, labels, as_of=dates[-1], k=2)
    scores[0][126] = table.assign(trained_through=table.date + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="immature training"):
        weekly_pair(scores, labels, as_of=dates[-1], k=2)


def _gate_inputs():
    return {
        window: {
            phase: {
                scenario: {
                    126: {"net_return": 0.03},
                    252: {
                        "net_return": 0.03 if window == "earlier" else 0.09,
                        "max_drawdown": 0.28,
                    },
                }
                for scenario in ("5", "10", "20", "delay")
            }
            for phase in range(4)
        }
        for window in ("holdout", "earlier", "course", "continuous")
    }


def test_training_gate_requires_interval_and_all_cost_scenarios():
    results = _gate_inputs()
    clean = training_gate(results, {"blocks": {"20": {"ci_95": [0.001, 0.002]}}})
    assert clean["priority_forward"]
    assert clean["development_10bp_median_net_differences"]["earlier"] == 0
    assert all(clean["checks"].values())
    assert json.dumps(clean, allow_nan=False)

    zero = training_gate(results, {"blocks": {"20": {"ci_95": [0.0, 0.002]}}})
    assert zero["primary_contains_zero"]
    assert zero["verdict"] == "证据不足"
    assert not zero["priority_forward"]

    results["course"][2]["delay"][252]["max_drawdown"] = 0.30
    pressure = training_gate(results, {"blocks": {"20": {"ci_95": [0.001, 0.002]}}})
    assert not pressure["checks"]["all_long_window_drawdowns_below_30pct"]
    assert pressure["drawdown_breaches"] == [
        {"window": "course", "scenario": "delay", "phase": 2, "max_drawdown": 0.30}
    ]
    assert not pressure["priority_forward"]
    del results["course"][2]["delay"]
    assert training_gate(results, {"blocks": {"20": None}})["status"] == "INCOMPLETE"
