import numpy as np
import pandas as pd
import pytest

from ashare_flow.backtest import simulate
from ashare_flow.config import Config
from ashare_flow.policies import (
    Replacement,
    cost_targets,
    historical_fees,
    switch_threshold,
    volatility_ranks,
)


def test_b4_uses_only_the_previous_126_volatilities():
    dates = pd.bdate_range("2020-01-01", periods=400)
    returns = np.random.default_rng(42).normal(0, 0.01, len(dates))
    index = pd.Series(100 * np.cumprod(1 + returns), index=dates)
    ranks = volatility_ranks(index)
    vol = index.pct_change().rolling(20).std().to_numpy()
    assert ranks.iloc[:146].eq(45).all()
    assert set(ranks.iloc[146:]) == {45, 60, 90}
    for i in range(146, len(index)):
        low, high = np.quantile(vol[i - 126 : i], [1 / 3, 2 / 3])
        assert ranks.iloc[i] == (90 if vol[i] > high else 60 if vol[i] > low else 45)
    index.iloc[250:] *= np.linspace(1.5, 3, 150)
    pd.testing.assert_series_equal(volatility_ranks(index).iloc[:250], ranks.iloc[:250])


@pytest.mark.parametrize(
    "date,tax,transfer",
    [
        ("2022-04-28", 0.001, 0.00002),
        ("2022-04-29", 0.001, 0.00001),
        ("2023-08-27", 0.001, 0.00001),
        ("2023-08-28", 0.0005, 0.00001),
    ],
)
def test_historical_fee_boundaries(date, tax, transfer):
    rates = historical_fees(pd.Timestamp(date), Config())
    assert (rates.stamp_tax, rates.transfer_fee) == (tax, transfer)


def test_b5_round_trip_cost_includes_commission_floor_slippage_and_margin():
    cfg = Config()
    assert switch_threshold(0, cfg) == np.inf
    assert switch_threshold(10_000, cfg) * 10_000 == pytest.approx(35.2)
    assert switch_threshold(100_000, cfg) * 10_000 == pytest.approx(30.2)


def test_b5_fills_vacancies_then_replaces_weakest_only_above_cost():
    names = list("ABCDEF")
    positions = {"A": 0, "C": 100, "E": 100, "F": 100, "ineligible": 100}
    scores = dict(zip(names, [10, 9, 8, 7, 6, 5], strict=True))
    # A fills the vacancy, B displaces F, D ties the cost of replacing E.
    assert cost_targets(names, positions, scores, 4, 1) == (list("ABCE"), 2, 1)
    assert cost_targets(names, positions, scores, 4, 0.99) == (list("ABCD"), 2, 2)


@pytest.mark.parametrize("scenario", ["blocked", "ineligible", "retained", "halt"])
def test_b5_uses_fills_and_allows_forced_sales(scenario):
    dates = pd.bdate_range("2025-01-06", periods=3)
    data = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"])
    panel = data.to_frame(index=False).assign(
        open=10.0,
        close=10.0,
        adj_factor=1.0,
        lot_size=100,
        can_buy=True,
        can_sell=True,
        eligible=True,
    )
    scores = panel.loc[:3, ["date", "symbol"]].assign(score=[1, 0, 0, 0.0001])
    policy = Replacement(
        "B5", None, {d: g.set_index("symbol").score for d, g in scores.groupby("date")}
    )
    cfg = Config(top_k=1, max_weight=1, initial_cash=10_000)
    panel.loc[2, "can_buy"] = scenario != "blocked"
    panel.loc[2, "eligible"] = scenario != "ineligible"
    if scenario == "halt":
        panel.loc[2, "close"] = 7
    daily, orders = simulate(panel, scores, cfg, policy=policy)
    if scenario == "blocked":
        assert orders.status.tolist() == ["blocked", "filled"]
        assert orders.symbol.tolist() == ["A", "B"]
    elif scenario == "ineligible":
        assert orders.symbol.tolist() == ["A", "A", "B"]
        assert orders.side.tolist() == ["buy", "sell", "buy"]
    elif scenario == "retained":
        assert orders.symbol.tolist() == ["A"]
        assert policy.events[-1]["approved"] == 0
    else:
        assert daily.halted.iloc[-1] and daily.exposure.iloc[-1] == 0
        assert orders.side.tolist() == ["buy", "sell"]
