import json

import pandas as pd
import pytest

from ashare_flow.backtest import select_targets, simulate
from ashare_flow.buffer_study import compare_buffer
from ashare_flow.config import Config
from ashare_flow.data import make_demo
from ashare_flow.study import study


def test_inclusive_exit_rank_and_fill_in_score_order():
    names = [str(i) for i in range(1, 51)]
    positions = {"30": 100, "45": 100, "46": 300, "31": 0}
    assert select_targets(names, positions, 30, 45) == names[:28] + ["30", "45"]
    assert select_targets(names, positions, 30, 30) == names[:30]
    assert select_targets(names, {}, 30, 45) == names[:30]
    assert select_targets(names, dict.fromkeys(names[1:], 100), 30, 45) == names[1:31]


@pytest.mark.parametrize("value", [0, 29, 45.5, True])
def test_bad_buffer_rank(value):
    with pytest.raises(ValueError, match="hold_rank"):
        select_targets([], {}, 30, value)


def flat_market():
    dates = pd.bdate_range("2025-01-06", periods=4)
    data = pd.MultiIndex.from_product([dates, list("ABC")], names=["date", "symbol"]).to_frame(
        index=False
    )
    panel = data.assign(
        open=10.0,
        close=10.0,
        adj_factor=1.0,
        lot_size=100,
        can_buy=True,
        can_sell=True,
        eligible=True,
    )
    # Day 1: A wins. Day 2: B leads but A is still second. Day 3: A falls to third.
    scores = data.iloc[:9].assign(score=[3, 2, 1, 2, 3, 1, 1, 3, 2])
    cfg = Config(
        top_k=1,
        initial_cash=10000,
        max_weight=1,
        commission=0,
        transfer_fee=0,
        min_commission=0,
        stamp_tax=0,
        slippage_bps=0,
    )
    return panel, scores, cfg


def test_hold_real_fills_and_exit_next_open():
    panel, scores, cfg = flat_market()
    daily, orders = simulate(panel, scores, cfg, hold_rank=2)
    assert orders.symbol.tolist() == ["A", "A", "B"]
    assert orders.date.tolist() == daily.date.iloc[[1, 3, 3]].tolist()
    assert orders.side.tolist() == ["buy", "sell", "buy"]
    panel.loc[3, "can_buy"] = False
    _, rejected = simulate(panel, scores, cfg, hold_rank=2)
    assert rejected.status.tolist() == ["blocked", "filled"]
    assert rejected.symbol.tolist() == ["A", "B"]
    assert rejected.date.iloc[-1] == daily.date.iloc[2]


def test_eligibility_and_risk_override_retention():
    panel, scores, cfg = flat_market()
    panel.loc[3, "eligible"] = False
    _, orders = simulate(panel, scores, cfg, hold_rank=2)
    assert orders.side.tolist() == ["buy", "sell", "buy"]
    assert orders.date.iloc[1] == panel.date.iloc[6]
    panel.loc[3, ["eligible", "close"]] = [True, 7.4]
    daily, orders = simulate(panel, scores, cfg, hold_rank=3)
    assert daily.halted.iloc[-1]
    assert orders.side.tolist() == ["buy", "sell"]


def test_original_replay_and_tamper_detection(tmp_path):
    panel = make_demo(105, 9)
    dates = pd.DatetimeIndex(panel.date.unique())
    baseline = tmp_path / "before"
    cfg = Config(top_k=3, max_weight=0.4, train_days=40)
    study(panel, pd.Series(100.0, index=dates), cfg, baseline, {}, start=dates[0])
    out = tmp_path / "after"
    report = compare_buffer(panel, baseline, out, hold_rank=3)
    assert report == json.loads((out / "comparison.json").read_text())
    for item in report["arms"].values():
        assert item["metrics"]["original"] == item["metrics"]["buffer"]
        assert item["delta"]["turnover_reduction"] == 0
        for case in item["stress"].values():
            assert case["original"] == case["buffer"]
    path = baseline / "price" / "daily.csv"
    edited = pd.read_csv(path)
    edited.loc[1, "equity"] += 1
    edited.to_csv(path, index=False)
    with pytest.raises(ValueError, match="Baseline replay differs"):
        compare_buffer(panel, baseline, tmp_path / "invalid", hold_rank=5)
