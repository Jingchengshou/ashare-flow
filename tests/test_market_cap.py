"""Trading mechanics for an external close-of-session market exposure cap."""

import pandas as pd
import pytest

from ashare_flow.backtest import simulate
from ashare_flow.config import Config


@pytest.fixture
def market():
    dates = pd.bdate_range("2024-03-01", periods=7)
    bars = pd.DataFrame({"date": dates}).assign(
        symbol="A",
        open=10.0,
        close=10.0,
        adj_factor=1.0,
        lot_size=100,
        can_buy=True,
        can_sell=True,
        eligible=True,
    )
    scores = bars.loc[[0, 5], ["date", "symbol"]].assign(score=1.0)
    cfg = Config(
        initial_cash=10_000,
        top_k=1,
        max_weight=1,
        commission=0,
        min_commission=0,
        transfer_fee=0,
        stamp_tax=0,
        slippage_bps=0,
    )
    return bars, scores, cfg


def test_close_cap_trims_at_next_open_and_only_adds_on_scheduled_signal(market):
    bars, scores, cfg = market
    caps = pd.Series([1, 1, 0.4, 1, 1, 1, 1], index=bars.date)
    daily, orders = simulate(bars, scores, cfg, market_caps=caps)
    assert daily.cap.tolist() == caps.tolist()
    assert daily.exposure.tolist() == [0, 1, 1, 0.4, 0.4, 0.4, 1]
    assert orders.date.tolist() == bars.date.iloc[[1, 3, 6]].tolist()
    assert orders.quantity.tolist() == [1000, 600, 600]


def test_temporary_zero_retries_blocked_exit_and_can_reenter(market):
    bars, scores, cfg = market
    bars.loc[2, "can_sell"] = False
    caps = pd.Series([1, 0, 1, 1, 1, 1, 1], index=bars.date)
    daily, orders = simulate(bars, scores, cfg, market_caps=caps)
    # The pending exit survives the rebound in the market cap at day 2's close.
    assert orders.status.tolist() == ["filled", "blocked", "filled", "filled"]
    assert orders.side.tolist() == ["buy", "sell", "sell", "buy"]
    assert orders.date.tolist() == bars.date.iloc[[1, 2, 3, 6]].tolist()
    assert daily.exposure.tolist() == [0, 1, 1, 0, 0, 0, 1]
    assert not daily.halted.any()


def test_drawdown_and_market_use_the_stricter_cap(market):
    bars, scores, cfg = market
    bars.loc[1, "close"] = 8.5
    bars.loc[2:, ["open", "close"]] = 8.5
    caps = pd.Series([1, 0.85, 0.3, 1, 1, 1, 1], index=bars.date)
    daily, _ = simulate(bars, scores, cfg, market_caps=caps)
    assert daily.cap.tolist() == [1, 0.65, 0.3, 0.65, 0.65, 0.65, 0.65]
    assert daily.exposure.iloc[[2, 3]].tolist() == pytest.approx([0.6, 0.3])


def test_drawdown_halt_survives_market_and_portfolio_recovery(market):
    bars, scores, cfg = market
    bars.loc[1, "close"] = 7.5
    caps = pd.Series([1, 0, 1, 1, 1, 1, 1], index=bars.date)
    daily, orders = simulate(bars, scores, cfg, market_caps=caps)
    assert daily.drawdown.iloc[2] == 0
    assert daily.halted.tolist() == [False] + [True] * 6
    assert daily.cap.tolist() == [1] + [0] * 6
    assert orders.side.tolist() == ["buy", "sell"]


def test_unrestricted_cap_reproduces_original_books_with_extra_history(market):
    bars, scores, cfg = market
    bars.loc[1, "close"] = 8.5
    caps = pd.Series(1.0, index=pd.bdate_range(end=bars.date.iloc[-1], periods=15))
    baseline = simulate(bars, scores, cfg)
    trial = simulate(bars, scores, cfg, market_caps=caps)
    for old, new in zip(baseline, trial, strict=True):
        pd.testing.assert_frame_equal(old, new, check_exact=True)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), "missing", "duplicate"])
def test_market_caps_reject_invalid_or_ambiguous_dates_and_values(market, bad):
    bars, scores, cfg = market
    caps = pd.Series(1.0, index=bars.date)
    if bad == "missing":
        caps = caps.drop(caps.index[3])
    elif bad == "duplicate":
        caps = pd.concat([caps, caps.iloc[[-1]]])
    else:
        caps.iloc[3] = bad
    with pytest.raises(ValueError):
        simulate(bars, scores, cfg, market_caps=caps)
