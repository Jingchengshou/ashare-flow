import numpy as np
import pandas as pd
import pytest

from ashare_flow.backtest import simulate
from ashare_flow.config import Config
from ashare_flow.v2_evaluation import (
    market_regime,
    paired_return_report,
    prediction_report,
    pressure_report,
    probability_report,
    reconstruct_ledger,
    reserve_gate,
    rolling_market_probabilities,
    screen_candidates,
    terminal_stress,
    trade_regime_report,
)


def test_prediction_report_uses_common_horizon_cutoff_and_paired_intervals():
    dates = pd.date_range("2023-01-06", periods=20, freq="W-FRI")
    symbols = ["A", "B", "C", "D"]
    labels = pd.DataFrame({"date": dates.repeat(4), "symbol": symbols * len(dates)})
    for horizon in (5, 10, 20):
        labels[f"target_h{horizon}"] = np.tile([-3, -1, 1, 3], len(dates)) / 100
        labels[f"label_end_h{horizon}"] = labels.date + pd.offsets.BDay(horizon + 1)
    scores = labels[["date", "symbol"]].assign(score=np.tile([0.1, 0.2, 1, 1], len(dates)))
    other = scores.assign(score=-scores.score)
    states = pd.Series(np.resize(["strong", "weak"], len(dates)), index=dates)
    weekly, info = prediction_report(
        {"H5": other, "H10": scores}, labels, as_of=dates[-1], k=1, states=states,
        family_sizes={"H10": 2},
    )
    assert info["complete_weeks"] == 15
    assert info["unmatured_or_unknown_weeks"] == 5
    assert len(weekly) == 15 * 3 * 2
    # C wins its tie with D, so the excess is +1%, but it is not an upper-decile hit.
    h20 = info["groups"]["H10"]["H20"]
    assert h20["top_excess"] == pytest.approx(0.01)
    assert h20["top_decile_hit"] == 0
    assert h20["states"]["strong"]["weeks"] == 8
    assert info["groups"]["H5"]["H20"]["bottom_decile_hit"] == 1
    paired = info["paired"]["H10"]["H20"]["top_excess"]
    assert paired["observations"] == 15
    assert paired["blocks"]["4"]["ci_95"] == pytest.approx([0.04, 0.04])
    assert paired["blocks"]["4"]["ci_bonferroni"] == pytest.approx([0.04, 0.04])
    assert paired["blocks"]["8"] is None
    _, same_horizon_control = prediction_report(
        {"H5": other, "H10": scores, "candidate": scores}, labels,
        as_of=dates[-1], k=1, references={"candidate": "H10"},
    )
    assert same_horizon_control["paired_control"]["candidate"] == "H10"
    assert same_horizon_control["paired"]["candidate"]["H20"]["top_excess"]["mean"] == 0
    with pytest.raises(ValueError, match="identical"):
        prediction_report({"H5": other.iloc[1:], "H10": scores}, labels, as_of=dates[-1], k=1)


def test_regime_ignores_future_features_and_outcomes_in_historical_forecasts():
    dates = pd.bdate_range("2023-01-02", periods=95)
    t = np.arange(len(dates))
    close = pd.Series(100 + t / 10 + np.sin(t / 5) * 5, index=dates)
    panel = pd.DataFrame({
        "date": dates.repeat(2), "symbol": ["A", "B"] * len(dates),
        "close": np.column_stack([close, 220 - close]).ravel(),
        "adj_factor": 1.0, "eligible": True,
    })
    panel = panel.loc[panel.symbol.eq("A") | panel.date.ge(dates[3])]
    modified = close.copy()
    modified.iloc[71:] *= 1.5
    changed_panel = panel.copy()
    changed_panel.loc[panel.date > dates[70], "close"] *= 0.5
    first = market_regime(close, panel, ma_days=8, momentum_days=5, volatility_days=5)
    changed = market_regime(modified, changed_panel, ma_days=8, momentum_days=5, volatility_days=5)
    before = first.loc[:dates[70], ["state", "momentum", "volatility", "advancing_fraction"]]
    pd.testing.assert_frame_equal(before, changed.loc[before.index, before.columns])
    assert first.state.iloc[8] == "strong"
    assert first.advancing_fraction.iloc[8] == 0.5
    first_p = rolling_market_probabilities(first, train_days=20, min_train_days=10)
    changed_p = rolling_market_probabilities(changed, train_days=20, min_train_days=10)
    fields = ["probability", "historical_prior", "train_days", "train_label_end"]
    pd.testing.assert_frame_equal(first_p.loc[:dates[70], fields], changed_p.loc[:dates[70], fields])
    assert first_p.train_label_end.eq(first_p.index).all()
    before_report = probability_report(first_p, dates[50], dates[70])
    assert before_report["observations"] == 11
    assert before_report == probability_report(changed_p, dates[50], dates[70])
    assert sum(row["n"] for row in before_report["probability"]["calibration"]) == 11


def test_screen_uses_risk_and_weak_window_floors_and_blocks_unverified_baseline():
    windows = ("initial", "weak", "recent")

    def arm(returns, dd=0.20, annualized=0.11):
        return {
            **{w: {str(bps): {"net_return": value, "max_drawdown": dd} for bps in (5, 10)}
               for w, value in zip(windows, returns, strict=True)},
            "continuous": {"5": {
                "annualized_return": annualized, "max_drawdown": dd, "turnover": 9,
            }},
        }

    results = {
        "H5": arm([0.1, -0.2, 0.5], annualized=0.10),
        "H10": arm([0.2, -0.15, 0.4]),
        "H20": arm([0.11, -0.16, 0.51]),
        "algorithm": arm([0.2, -0.1, 0.6], dd=0.30),
    }
    report = screen_candidates(results, windows=windows, weak_window="weak", allow_selection=True)
    assert report["selected"] == "H20"
    assert report["checks"]["H10"]["status"] == "PASS"
    assert report["checks"]["algorithm"]["status"] == "FAIL"
    unverified = screen_candidates(results, windows=windows, weak_window="weak", allow_selection=False)
    assert unverified["selected"] is None
    assert unverified["checks"]["H10"]["status"] == "BLOCKED"


def test_reconstruction_corporate_action_halt_overnight_and_terminal_marks():
    dates = pd.bdate_range("2024-04-01", periods=5)
    panel = pd.DataFrame({
        "date": dates, "symbol": "A", "open": [19.0, 20.0, 10.1, 9.5, 9.5],
        "close": [19.0, 20.0, 10.4, 9.5, 9.5], "adj_factor": [1.0, 1.0, 2.0, 2.0, 2.0],
        "can_buy": [True, True, True, True, False], "can_sell": [True, True, True, True, False],
        "amount": [100_000, 100_000, 100_000, 100_000, 0], "eligible": True, "lot_size": 100,
    })
    scores = pd.DataFrame({"date": dates[:1], "symbol": "A", "score": 1.0})
    config = Config(top_k=1, max_weight=0.05)
    daily, orders = simulate(panel, scores, config)
    audit, holdings = reconstruct_ledger(panel, daily, orders, config.initial_cash)
    assert holdings.quantity.tolist() == [2500, 5000, 5000, 5000]
    assert holdings.suspended.tolist() == [False, False, False, True]
    assert audit.overnight_pnl_cny.iloc[2] == pytest.approx(500)
    terminal = terminal_stress(daily, {"A": holdings.marked_cny.iloc[-1]})
    assert terminal["blocked_value_cny"] == 47_500
    assert terminal["stresses"]["100"]["final_equity_cny"] == pytest.approx(daily.cash.iloc[-1])
    assert terminal["stresses"]["30"]["final_equity_cny"] == pytest.approx(
        daily.equity.iloc[-1] - 0.3 * 47_500
    )
    states = pd.Series(["strong", "weak", "strong", "weak", "weak"], index=dates)
    attribution = trade_regime_report(daily, orders, states)
    assert attribution["strong"]["days"] == 2
    assert attribution["strong"]["filled_orders"] == 1
    assert attribution["weak"]["filled_orders"] == 0
    corrupted = daily.copy()
    corrupted.loc[1, "cash"] += 0.01
    with pytest.raises(ValueError, match="Independent cash"):
        reconstruct_ledger(panel, corrupted, orders, config.initial_cash)


def test_paired_daily_blocks_pressure_date_and_reserve_eligibility():
    dates = pd.bdate_range("2024-01-01", periods=100)
    base = pd.Series(100.0, index=dates)
    arm = base * pd.Series(1.0001 ** np.arange(len(dates)), index=dates)
    info = paired_return_report(base, arm, family_size=4)
    assert info["observations"] == 99
    assert info["blocks"]["40"]["ci_bonferroni"] == pytest.approx([0.0252, 0.0252])
    daily = pd.DataFrame({
        "date": dates[:3], "drawdown": [0, 0.299, 0.3], "exposure": [0.0, 0.2, 0.1],
        "equity": [100, 70.1, 70],
    })
    pressure = pressure_report(daily)
    assert pressure["first_date"] == "2024-01-03"
    assert pressure["exposure_at_first_touch"] == 0.1
    marks = pd.DataFrame({
        "date": [dates[2]], "symbol": ["A"], "marked_cny": [7.0],
        "blocked_sale": [True], "suspended": [True],
    })
    booked = pressure_report(daily, holdings=marks)
    assert booked["holdings_at_first_touch"] == [
        {"symbol": "A", "portfolio_fraction": 0.1, "blocked_sale": True, "suspended": True}
    ]
    both = {bps: {"net_return": 0.02, "max_drawdown": 0.15} for bps in (5, 10)}
    safe = pressure_report(daily.iloc[:2])
    assert reserve_gate(both, both, pressures={"20": safe, "delay": safe})["eligible_for_observation"]
    assert not reserve_gate(both, both, pressures={"20": pressure, "delay": safe})[
        "eligible_for_observation"
    ]
    diagnostic = reserve_gate(both, both, pressures={"20": safe, "delay": safe}, candidate_selected=False)
    assert diagnostic["audit_complete"]
    assert diagnostic["diagnostic_only"]
    assert diagnostic["numerical_gate_passed"]
    assert not diagnostic["eligible_for_observation"]
    incomplete = reserve_gate(both, both, pressures={"20": safe})
    assert not incomplete["audit_complete"]


def test_pressure_gate_vetoes_also_on_a_development_window_touch():
    scenarios = {bps: {"net_return": 0.02, "max_drawdown": 0.15} for bps in (5, 10)}
    baseline = {"20": {"touched": False}, "delay": {"touched": False}}
    untouched = reserve_gate(
        scenarios, scenarios, pressures={**baseline, "continuous/delay": {"touched": False}}
    )
    assert untouched["eligible_for_observation"]

    touched = reserve_gate(
        scenarios, scenarios, pressures={**baseline, "continuous/delay": {"touched": True}}
    )
    assert touched["audit_complete"]
    assert not touched["numerical_gate_passed"]
    assert not touched["eligible_for_observation"]

    incomplete = reserve_gate(scenarios, scenarios, pressures={**baseline, "continuous/delay": {}})
    assert not incomplete["audit_complete"]
    assert not incomplete["eligible_for_observation"]
