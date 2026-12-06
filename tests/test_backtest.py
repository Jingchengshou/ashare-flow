from types import SimpleNamespace

import pandas as pd
import pytest

from ashare_flow.backtest import risk_cap, simulate


def settings(**kwargs):
    values = {
        "initial_cash": 10_000,
        "top_k": 1,
        "max_weight": 1,
        "commission": 0,
        "min_commission": 0,
        "transfer_fee": 0,
        "stamp_tax": 0,
        "slippage_bps": 0,
        "drawdown_limit": 0.30,
    }
    return SimpleNamespace(**(values | kwargs))


def bars(n, symbols="AB"):
    frame = pd.MultiIndex.from_product(
        [pd.bdate_range("2024-01-02", periods=n), list(symbols)], names=["date", "symbol"]
    ).to_frame(index=False)
    return frame.assign(
        open=10.0,
        close=10.0,
        lot_size=100,
        adj_factor=1.0,
        can_buy=True,
        can_sell=True,
        eligible=True,
    )


def signal(panel, rows):
    dates = sorted(panel.date.unique())
    return pd.DataFrame([(dates[i], s, v) for i, s, v in rows], columns=["date", "symbol", "score"])


def test_next_open_costs_and_t_plus_one():
    df = bars(3)
    cfg = settings(slippage_bps=10, min_commission=5, transfer_fee=1e-5, stamp_tax=0.0005)
    daily, log = simulate(df, signal(df, [(0, "A", 1), (1, "B", 1)]), cfg)
    assert log.side.tolist() == ["buy", "sell", "buy"]
    assert log.date.tolist() == list(df.date.unique()[[1, 2, 2]])
    assert log.quantity.tolist() == [900, 900, 900]
    assert log.price.tolist() == pytest.approx([10.01, 9.99, 10.01])
    assert log.fee.iloc[1] == pytest.approx(5 + 9.99 * 900 * 0.00051)
    assert daily.equity.iloc[-1] == pytest.approx(10_000 - 27 - log.fee.sum())
    assert (daily.cash >= 0).all()


def test_locked_sale_retries_and_cannot_finance_purchase():
    df = bars(4)
    df.loc[4, "can_sell"] = False
    daily, log = simulate(df, signal(df, [(0, "A", 1), (1, "B", 1)]), settings())
    assert log.status.tolist() == ["filled", "blocked", "insufficient_cash", "filled"]
    assert log.quantity.tolist() == [1000, 0, 0, 1000]
    assert daily.cash.tolist() == [10_000, 0, 0, 10_000]


def test_rank_filter_and_locked_buy():
    df = bars(2)
    df.loc[0, "eligible"] = False
    df.loc[3, "can_buy"] = False
    daily, log = simulate(df, signal(df, [(0, "A", 2), (0, "B", 1)]), settings())
    assert log.symbol.tolist() == ["B"]
    assert log.status.tolist() == ["blocked"]
    assert daily.exposure.eq(0).all()


def test_risk_off_triggers_without_new_signal_and_stays_latched():
    df = bars(5, "A")
    df.loc[1, "close"] = 7.5
    df.loc[2:, ["open", "close"]] = 7.5
    df.loc[2, "can_sell"] = False
    daily, log = simulate(df, signal(df, [(0, "A", 1), (3, "A", 1)]), settings())
    assert daily.halted.tolist() == [False, True, True, True, True]
    assert log.status.tolist() == ["filled", "blocked", "filled"]
    assert daily.cash.iloc[-1] == 7500
    assert daily.drawdown.max() == pytest.approx(0.25)


def test_trim_and_adjustment():
    df = bars(4, "A")
    df.loc[2:, "adj_factor"] = 2
    df.loc[2:, "open"] = 5.0
    df.loc[2:, "close"] = 4.5
    df.loc[3, "open"] = 4.5
    daily, log = simulate(df, signal(df, [(0, "A", 1)]), settings())
    assert daily.equity.tolist() == [10_000, 10_000, 9000, 9000]
    assert log.quantity.tolist() == [1000, 300]
    assert daily.exposure.iloc[-1] == pytest.approx(0.85)


def test_scaled_thresholds():
    assert [risk_cap(i / 100, 0.3) for i in [0, 8, 12, 16, 20, 25]] == [1, 0.85, 0.65, 0.45, 0.2, 0]
    assert risk_cap(0.125, 0.15) == 0
