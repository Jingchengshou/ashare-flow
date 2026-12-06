"""Midweek additions must not behave like a fresh weekly stock selection."""

import pandas as pd
import pytest

from ashare_flow.backtest import simulate
from ashare_flow.config import Config


@pytest.fixture
def week():
    dates = pd.bdate_range("2024-03-01", periods=6)
    bars = pd.MultiIndex.from_product([dates, list("ABC")], names=["date", "symbol"])
    bars = bars.to_frame(index=False).assign(
        open=10.0,
        close=10.0,
        adj_factor=1.0,
        lot_size=100,
        can_buy=True,
        can_sell=True,
        eligible=True,
    )
    scores = bars.loc[:2, ["date", "symbol"]].assign(score=[2, 3, 1])
    cfg = Config(
        initial_cash=20_000,
        top_k=2,
        max_weight=0.5,
        commission=0,
        min_commission=0,
        transfer_fee=0,
        stamp_tax=0,
        slippage_bps=0,
    )
    caps = pd.Series([0.4, 0.4, 0.85, 1, 1, 1], index=dates)
    restore = pd.Series([False, False, True, False, True, True], index=dates)
    return bars, scores, cfg, caps, restore


def test_add_next_open_in_weekly_rank_order_only_when_enabled_and_cap_rises(week):
    bars, scores, cfg, caps, restore = week
    daily, orders = simulate(bars, scores, cfg, market_caps=caps, restore_on=restore)
    assert daily.exposure.tolist() == [0, 0.4, 0.4, 0.8, 0.8, 0.8]
    assert orders.symbol.tolist() == list("BABA")
    assert orders.quantity.tolist() == [400] * 4
    assert orders.date.tolist() == caps.index[[1, 1, 3, 3]].tolist()


def test_disabled_recovery_preserves_original_ledger(week):
    bars, scores, cfg, caps, restore = week
    expected = simulate(bars, scores, cfg, market_caps=caps)
    actual = simulate(bars, scores, cfg, market_caps=caps, restore_on=restore & False)
    for old, new in zip(expected, actual, strict=True):
        pd.testing.assert_frame_equal(old, new, check_exact=True)


@pytest.mark.parametrize("reason", ["missed_entry", "ineligible_at_close", "blocked_at_open"])
def test_restore_only_filled_eligible_positions_and_expire_blocked_buys(week, reason):
    bars, scores, cfg, caps, restore = week
    day, column = {
        "missed_entry": (1, "can_buy"),
        "ineligible_at_close": (2, "eligible"),
        "blocked_at_open": (3, "can_buy"),
    }[reason]
    bars.loc[(bars.date == caps.index[day]) & (bars.symbol == "A"), column] = False
    _, orders = simulate(bars, scores, cfg, market_caps=caps, restore_on=restore)
    later = orders.loc[orders.date > caps.index[1]]
    assert later.loc[later.quantity > 0, "symbol"].tolist() == ["B"]
    assert later.status.tolist() == (
        ["filled", "blocked"] if reason == "blocked_at_open" else ["filled"]
    )
    assert orders.side.eq("buy").all()


def test_pending_sale_survives_recovery_and_cannot_turn_into_an_addition(week):
    bars, scores, cfg, caps, restore = week
    caps.iloc[1] = 0.2
    bars.loc[(bars.date == caps.index[2]) & (bars.symbol == "B"), "can_sell"] = False
    _, orders = simulate(bars, scores, cfg, market_caps=caps, restore_on=restore)
    assert orders.loc[orders.symbol == "B", "status"].tolist() == ["filled", "blocked", "filled"]
    reopened = orders.loc[orders.date == caps.index[3]]
    assert reopened[["symbol", "side", "quantity"]].values.tolist() == [
        ["B", "sell", 200],
        ["A", "buy", 600],
    ]


def test_midweek_addition_does_not_trim_an_overweight_winner(week):
    bars, scores, cfg, caps, restore = week
    bars.loc[(bars.date >= caps.index[3]) & (bars.symbol == "B"), ["open", "close"]] = 40
    _, orders = simulate(bars, scores, cfg, market_caps=caps, restore_on=restore)
    assert orders.side.eq("buy").all()
    assert orders.loc[orders.date == caps.index[3], "symbol"].tolist() == ["A"]
    assert orders.quantity.iloc[-1] == 700  # Aggregate cap binds before the per-name target.


def test_drawdown_limit_still_clips_a_midweek_addition(week):
    bars, scores, cfg, caps, restore = week
    bars.loc[(bars.date >= caps.index[2]) & (bars.symbol == "B"), ["open", "close"]] = 3.0
    daily, orders = simulate(bars, scores, cfg, market_caps=caps, restore_on=restore)
    assert daily.cap.iloc[2] == 0.65
    assert orders.loc[orders.date == caps.index[3], "quantity"].tolist() == [1400, 100]
    assert daily.exposure.iloc[3] == pytest.approx(10_400 / 17_200)


def test_weekly_selection_supersedes_midweek_restore(week):
    bars, scores, cfg, caps, restore = week
    replacement = scores.assign(date=caps.index[2], score=[3, 1, 2])
    signals = pd.concat([scores, replacement], ignore_index=True)
    expected = simulate(bars, signals, cfg, market_caps=caps)
    actual = simulate(bars, signals, cfg, market_caps=caps, restore_on=restore)
    for old, new in zip(expected, actual, strict=True):
        pd.testing.assert_frame_equal(old, new, check_exact=True)


@pytest.mark.parametrize("bad", ["missing", "duplicate", "integer", "null"])
def test_restore_requires_one_boolean_per_session(week, bad):
    bars, scores, cfg, caps, restore = week
    invalid = {
        "missing": restore.iloc[:-1],
        "duplicate": pd.concat([restore, restore.iloc[:1]]),
        "integer": restore.astype(int),
        "null": restore.astype("boolean").mask(restore),
    }[bad]
    with pytest.raises(ValueError):
        simulate(bars, scores, cfg, market_caps=caps, restore_on=invalid)
