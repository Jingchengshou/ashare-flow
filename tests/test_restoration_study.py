import pandas as pd
import pytest

from ashare_flow.backtest import quote_days, simulate
from ashare_flow.config import Config
from ashare_flow.restoration import matched_weeks, rebound_gate


def test_rebound_thresholds_and_no_future_prices():
    days = pd.bdate_range("2024-03-01", periods=9)
    index = pd.Series([100, 102, 100, 101, 102, 103, 108, 111, 115], index=days)
    caps = pd.Series([0.3, 0.6, 0.3, 0.3, 0.3, 0.85, 1, 0.3, 0.3], index=days)
    gate = rebound_gate(index, caps)
    assert gate[gate].index.tolist() == [days[1], days[5]]
    pd.testing.assert_series_equal(gate.iloc[:6], rebound_gate(index.iloc[:6], caps.iloc[:6]))
    with pytest.raises(ValueError, match="Align"):
        rebound_gate(index.iloc[:-1], caps)


@pytest.mark.parametrize("end_change", [-1, 1])
def test_matched_week_uses_next_signal_close_including_its_open_and_skips_tail(
    tmp_path, end_change
):
    dates = pd.bdate_range("2024-01-01", periods=7)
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
    bars.loc[3, "close"] += end_change
    cfg = Config(
        top_k=1,
        max_weight=1,
        initial_cash=10_000,
        commission=0,
        min_commission=0,
        transfer_fee=0,
        stamp_tax=0,
        slippage_bps=0,
    )
    scores = bars.loc[[0, 3], ["date", "symbol"]].assign(score=1.0)
    caps = pd.Series([0.2, 0.4, 0.6, 0.2, 0.5, 0.5, 0.5], index=dates)
    flags = pd.Series(True, index=dates)
    daily, orders = simulate(bars, scores, cfg, market_caps=caps, restore_on=flags)
    stats = matched_weeks(
        bars, scores, cfg, tuple(quote_days(bars)), 1, caps, flags, daily, orders, tmp_path
    )
    assert stats["complete"] == stats["incomplete"] == 1
    assert stats["fills"] == stats["fill_days"] == 3
    assert stats["loss_cny"] + stats["gain_cny"] == 400 * end_change
    assert stats["negative"] == int(end_change < 0)
    omit = stats["posthoc_best_week_omitted"]
    if end_change > 0:
        assert omit["positive_share"] == 1
        assert omit["week_delta_cny"] == 400
        assert omit["full_net_return"] == pytest.approx(0.0)
    else:
        assert omit is None
    weeks = pd.read_csv(tmp_path / "weeks.csv")
    assert weeks.fills.tolist() == [2, 1]
    assert pd.isna(weeks.delta_cny.iloc[1])


def test_disabled_gate_with_last_day_signal_has_no_additions(tmp_path):
    dates = pd.bdate_range("2024-03-01", periods=6)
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
    cfg = Config()
    caps, flags = pd.Series(1.0, index=dates), pd.Series(False, index=dates)
    daily, orders = simulate(bars, scores, cfg)
    stats = matched_weeks(
        bars, scores, cfg, tuple(quote_days(bars)), 45, caps, flags, daily, orders, tmp_path
    )
    assert stats.pop("posthoc_best_week_omitted") is None
    assert all(v == 0 for v in stats.values())
    assert pd.read_csv(tmp_path / "weeks.csv").empty
