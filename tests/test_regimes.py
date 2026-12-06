import hashlib

import numpy as np
import pandas as pd
import pytest

from ashare_flow.regime_study import attribution, load_scores
from ashare_flow.regimes import market_states


def series(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-02", periods=len(values)))


@pytest.mark.parametrize(
    "prices,expected",
    [
        ([100] * 60, 0.30),
        ([100] * 40 + [102] * 19 + [100], 0.60),
        ([102] * 40 + [100] * 19 + [103], 0.85),
        ([100] * 59 + [101], 1.0),
        ([100] * 59 + [94], 0.10),
        ([100] + [88] * 59, 0.10),
        ([100] * 54 + [110] + [102] * 5, 0.10),
    ],
)
def test_states_warmup_strict_votes_and_stress_override(prices, expected):
    states = market_states(series(prices))
    assert states.iloc[:59].isna().all().all()
    assert states.market_cap.iloc[-1] == expected


def test_no_lookahead_and_invalid_index_rejected():
    close = series(100 + np.sin(np.arange(200) / 8) * 8)
    reference = market_states(close.iloc[:160])
    close.iloc[160:] *= 0.5
    pd.testing.assert_frame_equal(market_states(close).iloc[:160], reference)
    for invalid in [
        close.iloc[::-1],
        pd.concat([close, close.iloc[-1:]]),
        close * np.nan,
        close * 0,
    ]:
        with pytest.raises(ValueError):
            market_states(invalid)


def test_score_provenance_and_label_maturity(tmp_path):
    path = tmp_path / "scores.csv"
    ref = {"start": "2026-06-12", "signal_weeks": 1}
    for trained in ["2026-06-11", "2026-06-15"]:
        path.write_text(f"date,symbol,score,trained_through\n2026-06-12,A,1,{trained}\n")
        ref["score_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        if trained == "2026-06-11":
            assert len(load_scores(path, ref)) == 1
        else:
            with pytest.raises(ValueError, match="training dates"):
                load_scores(path, ref)
    path.write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        load_scores(path, ref)


def test_daily_gap_breakdown_uses_realized_direction_only_for_reporting():
    curves = pd.DataFrame(
        {
            "csi300": [1, 1.1, 1.1, 1],
            "R0": [1, 1, 1, 1],
            "R1": [1, 0.9, 0.9, 0.99],
        }
    )
    by_day = attribution(curves)
    assert [by_day[k]["days"] for k in ("up", "down", "flat")] == [1, 1, 1]
    assert by_day["up"]["sum_daily_gap"] == pytest.approx(-0.1)
    assert by_day["down"]["sum_daily_gap"] == pytest.approx(0.1)


def test_replay_lag_uses_pre_signal_close_and_verifies_previous_book(tmp_path):
    from ashare_flow.backtest import quote_days, simulate
    from ashare_flow.config import Config
    from ashare_flow.regime_study import replay

    close = series([100] * 60 + [101] * 4)
    bars = pd.DataFrame({"date": close.index[-4:]}).assign(
        symbol="A",
        open=10.0,
        close=10.0,
        adj_factor=1.0,
        lot_size=100,
        can_buy=True,
        can_sell=True,
        eligible=True,
    )
    scores = bars.loc[[0], ["date", "symbol"]].assign(score=0.1)
    cfg = Config(
        top_k=1,
        max_weight=1,
        commission=0,
        min_commission=0,
        transfer_fee=0,
        stamp_tax=0,
        slippage_bps=0,
    )
    daily, orders = simulate(bars, scores, cfg)
    daily.to_csv(tmp_path / "daily.csv", index=False)
    orders.to_csv(tmp_path / "orders.csv", index=False)
    args = bars, scores, cfg, close, market_states(close), tuple(quote_days(bars)), tmp_path
    result = replay(*args, tmp_path / "case", 45)
    for name, cap in [("R0", 1), ("R1", 1), ("R2", 0.60), ("R3", 0.30)]:
        book = pd.read_csv(tmp_path / "case" / name / "daily.csv")
        assert book.cap.iloc[0] == cap
        assert book.exposure.iloc[1] == pytest.approx(cap)
        assert result["metrics"][name]["meets_targets"] is None
    daily.loc[1, "cash"] += 1
    daily.to_csv(tmp_path / "daily.csv", index=False)
    with pytest.raises(ValueError, match="Baseline replay differs"):
        replay(*args, tmp_path / "wrong", 45)
