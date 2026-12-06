"""Software fixtures for attribution. No synthetic prices enter the study."""

from dataclasses import replace

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from ashare_flow.backtest import _fee, risk_cap, simulate
from ashare_flow.config import Config
from ashare_flow.policies import historical_fees
from ashare_flow.v2_evaluation import reconstruct_ledger
from ashare_flow.v28_risk import (
    _liquidation,
    end_decomposition,
    extended_risk_cap,
    fixed_fill_book,
)


@pytest.mark.parametrize(
    "drawdown,original,diagnostic",
    [
        (0.0, 1.0, 1.0),
        (0.08, 0.85, 0.85),
        (0.12, 0.65, 0.65),
        (0.16, 0.45, 0.45),
        (0.20, 0.20, 0.20),
        (0.24999, 0.20, 0.20),
        (0.25, 0.0, 0.20),
        (0.29999, 0.0, 0.20),
        (0.30, 0.0, 0.0),
    ],
)
def test_risk_boundaries(drawdown, original, diagnostic):
    assert risk_cap(drawdown, 0.30) == original
    assert extended_risk_cap(drawdown, 0.30) == diagnostic


def _shock_fixture():
    dates = pd.bdate_range("2024-04-01", periods=7)
    panel = pd.DataFrame(
        {
            "date": dates,
            "symbol": "X",
            "open": [100.0, 100.0, 60.0, 60.0, 60.0, 100.0, 100.0],
            "close": [100.0, 73.0, 60.0, 60.0, 60.0, 100.0, 100.0],
            "adj_factor": 1.0,
            "lot_size": 1,
            "amount": 1,
            "eligible": True,
            "can_buy": True,
            "can_sell": [True, True, False, False, True, True, True],
        }
    )
    cfg = Config(
        initial_cash=10_000,
        top_k=1,
        max_weight=1.0,
        slippage_bps=0,
        min_commission=0,
        commission=0,
        stamp_tax=0,
        transfer_fee=0,
    )
    scores = panel.loc[panel.date.isin(dates[[0, 4, 5]]), ["date", "symbol"]].assign(score=1.0)
    return dates, panel, cfg, scores


def test_diagnostic_halt_sells_later_and_never_restarts_after_recovery():
    dates, panel, cfg, scores = _shock_fixture()
    original, _ = simulate(panel, scores, cfg)
    diagnostic, orders = simulate(panel, scores, cfg, risk_policy=extended_risk_cap)
    assert original.loc[1, "halted"]
    assert diagnostic.loc[1, "cap"] == 0.20 and not bool(diagnostic.loc[1, "halted"])
    assert diagnostic.loc[2, "halted"] and diagnostic.loc[2, "cap"] == 0
    assert diagnostic.loc[2:, "halted"].all()
    _, marked = reconstruct_ledger(panel, diagnostic, orders, cfg.initial_cash)
    halt = _liquidation(diagnostic, orders, marked)
    assert halt["trigger_date"] == str(dates[2].date())
    assert halt["next_execution_session"] == str(dates[3].date())
    assert halt["first_sell_attempt"] == str(dates[3].date())
    assert halt["first_sell_fill"] == halt["actual_clearance_date"] == str(dates[4].date())
    assert halt["blocked_exit_symbols"] == ["X"]
    assert halt["subsequent_empty_closes"] == 3
    assert orders.loc[orders.date.ge(dates[2]) & orders.side.eq("buy"), "quantity"].empty


def test_fixed_fill_repricing_uses_actual_open_direction_and_historical_fees():
    dates = pd.to_datetime(["2022-04-28", "2022-04-29", "2023-08-28"])
    panel = pd.DataFrame({"date": dates, "symbol": "X", "open": [10.0, 15.0, 12.0]})
    cfg = Config(initial_cash=10_000)
    orders = panel.iloc[1:].rename(columns={"open": "price"}).copy()
    orders["side"] = ["buy", "sell"]
    orders["quantity"] = 100
    orders["price"] *= [1.0005, 0.9995]
    orders["fee"] = [
        _fee(bar.price * bar.quantity, bar.side, historical_fees(bar.date, cfg))
        for bar in orders.itertuples()
    ]
    cash = [10_000, 10_000 - orders.price.iloc[0] * 100 - orders.fee.iloc[0]]
    cash.append(cash[-1] + orders.price.iloc[1] * 100 - orders.fee.iloc[1])
    daily = pd.DataFrame(
        {"date": dates, "equity": [cash[0], cash[1] + 1500, cash[2]], "cash": cash}
    )
    repriced, fills, audit = fixed_fill_book(panel, daily, orders, cfg)
    assert_frame_equal(
        fills[["date", "symbol", "side", "quantity"]],
        orders[["date", "symbol", "side", "quantity"]].reset_index(drop=True),
    )
    assert fills.price.tolist() == pytest.approx([15.015, 11.988])
    assert repriced.cash.tolist() == pytest.approx(
        [
            cash[0],
            cash[1] - 0.75 - (fills.fee.iloc[0] - orders.fee.iloc[0]),
            cash[2] - 1.35 - (fills.fee.sum() - orders.fee.sum()),
        ]
    )
    assert (repriced.equity - repriced.cash).tolist() == pytest.approx([0, 1500, 0])
    assert not audit["executable"]


def test_fixed_fill_detects_cash_gap_without_amending_share_counts():
    dates, panel, config, scores = _shock_fixture()
    quiet = panel.assign(open=100.0, close=100.0, can_sell=True)
    daily, orders = simulate(quiet, scores, config)
    changed, fills, audit = fixed_fill_book(quiet, daily, orders, replace(config, slippage_bps=0))
    assert audit["first_cash_shortfall"] == str(dates[1].date())
    assert audit["largest_cash_gap_cny"] == pytest.approx(10.0)
    assert fills.quantity.tolist() == [100]
    assert changed.cash.iloc[-1] == pytest.approx(-10.0)


def test_diagnostic_replay_prefix_is_independent_of_future_prices():
    dates, panel, config, scores = _shock_fixture()
    original, orders = simulate(panel, scores, config, risk_policy=extended_risk_cap)
    changed = panel.copy()
    changed.loc[changed.date.gt(dates[2]), ["open", "close"]] *= 3
    changed.loc[changed.date.gt(dates[2]), "can_sell"] = True
    later, later_orders = simulate(changed, scores, config, risk_policy=extended_risk_cap)
    assert_frame_equal(original.loc[original.date.le(dates[2])], later.loc[later.date.le(dates[2])])
    assert_frame_equal(
        orders.loc[orders.date.le(dates[2])], later_orders.loc[later_orders.date.le(dates[2])]
    )


def test_fixed_fill_repricing_rejects_nonmatching_quote_dates():
    dates, panel, config, scores = _shock_fixture()
    daily, orders = simulate(panel, scores, config)
    without_fill_quote = panel.loc[panel.date.ne(dates[1])]
    with pytest.raises(ValueError, match="Missing or invalid open"):
        fixed_fill_book(without_fill_quote, daily, orders, config)


def test_decomposition_reconciles_and_preserves_signed_components():
    paths = {
        k: pd.DataFrame({"equity": [100.0, end]})
        for k, end in {"A": 125.0, "B": 115.0, "C": 130.0, "D": 110.0}.items()
    }
    result = end_decomposition(paths, 100.0)
    assert result["components"] == {
        "direct_cost_B_minus_A_cny": -10.0,
        "dynamic_path_C_minus_B_cny": 15.0,
        "pause_D_minus_C_cny": -20.0,
        "total_D_minus_A_cny": -15.0,
    }
    assert result["reconciliation_error_cny"] == 0
