import numpy as np
import pandas as pd
import pytest

from ashare_flow.factor_blocks import BLOCKS, add_blocks
from ashare_flow.features import build_features


@pytest.fixture
def sample():
    days = pd.bdate_range("2024-03-01", periods=35)
    i = np.arange(len(days))
    benchmark = pd.Series(100 + np.sin(i) + i / 10, index=days)
    parts = []
    for j, symbol in enumerate("ABCD"):
        price = 100 + i * (j - 1) + np.sin(i / 3)
        amount = 100.0 + i + j
        factor = np.where(i < 20, 1.0, 2.0)
        flow = np.full(len(i), 0.04 - 0.01 * j)
        if symbol == "A":
            flow[-6:] = [-0.01, -0.02, 0, 0.1, 0.2, 0.3]
            amount[-1] = 50.0
        if symbol == "B":
            price[-1] = 125
            amount[-1] = 300.0
        parts.append(
            pd.DataFrame(
                {
                    "date": days,
                    "symbol": symbol,
                    "close": price / factor,
                    "high": (price + 1) / factor,
                    "low": (price - 1) / factor,
                    "amount": amount,
                    "adj_factor": factor,
                    "eligible": symbol != "D",
                    "industry": "other" if symbol == "C" else "sector",
                    "buy_lg_amount": flow.clip(min=0) * amount,
                    "sell_lg_amount": (-flow).clip(min=0) * amount,
                    "buy_elg_amount": 0.0,
                    "sell_elg_amount": 0.0,
                }
            )
        )
    return pd.concat(parts, ignore_index=True), benchmark


def test_flow_and_strength_use_only_current_eligible_peers(sample):
    raw, index = sample
    rows = add_blocks(build_features(raw), index)
    last = rows.loc[rows.date == index.index[-1]].set_index("symbol")
    a, b = last.loc["A"], last.loc["B"]
    assert a.flow_streak_10d == 3
    assert b.flow_streak_10d == 10
    assert a.flow_accel_3d == pytest.approx(0.21)
    assert a.flow_price_gap_5d == pytest.approx(1 - 1 / 3)
    assert np.isnan(last.at["D", "flow_price_gap_5d"])
    assert a.peer_excess_5d == pytest.approx(a.ret_5d - b.ret_5d)
    assert a.peer_excess_20d == pytest.approx(a.ret_20d - b.ret_20d)
    assert np.isnan(last.at["C", "peer_excess_5d"])
    assert a.market_excess_20d == pytest.approx(a.ret_20d - (index.iloc[-1] / index.iloc[-21] - 1))


def test_amount_uses_prior_sessions_and_risk_matches_direct_regression(sample):
    raw, index = sample
    rows = add_blocks(build_features(raw), index)
    a = rows[rows.symbol == "A"]
    b = rows[rows.symbol == "B"]
    today = a.iloc[-1]
    assert today.quiet_pullback == pytest.approx(
        -today.ret_1d * (1 - 50 / a.amount.iloc[-21:-1].mean())
    )
    assert today.active_breakout == 0
    prior = b.iloc[-21:-1]
    breakout = 125 / (prior.high * prior.adj_factor).max() - 1
    assert b.iloc[-1].active_breakout == pytest.approx(breakout * (300 / prior.amount.mean() - 1))
    assert b.iloc[-1].amount_z_20d == pytest.approx(
        (300 - prior.amount.mean()) / prior.amount.std()
    )
    prices = (a.close * a.adj_factor).iloc[-20:]
    assert today.drawdown_20d == pytest.approx(1 - prices.iloc[-1] / prices.max())
    y = a.ret_1d.iloc[-20:].to_numpy()
    x = np.column_stack([np.ones(20), index.pct_change().iloc[-20:]])
    residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    assert today.idio_vol_20d == pytest.approx(np.sqrt((residual**2).sum() / 18))
    assert today.downside_rms_20d == pytest.approx(np.sqrt((y.clip(max=0) ** 2).mean()))


def test_prefix_invariance_missing_data_and_zero_variance(sample):
    raw, index = sample
    base = build_features(raw)
    full = add_blocks(base, index)
    cutoff = index.index[25]
    prefix = add_blocks(build_features(raw.loc[raw.date <= cutoff]), index.loc[:cutoff])
    pd.testing.assert_frame_equal(prefix, full.loc[full.date <= cutoff], check_exact=True)
    pd.testing.assert_frame_equal(full[base.columns], base, check_exact=True)
    assert len(set(full) - set(base)) == 12
    assert full.loc[full.date == index.index[18], BLOCKS["F4"]].isna().all().all()
    missing = base.assign(flow_1d=np.nan, flow_5d=np.nan)
    unavailable = add_blocks(missing, index)
    assert unavailable[BLOCKS["F1"]].isna().all().all()
    for block in ("F2", "F3", "F4"):
        pd.testing.assert_frame_equal(unavailable[BLOCKS[block]], full[BLOCKS[block]])
    flat = add_blocks(base.assign(amount=42.0), index * 0 + 100)
    assert flat[["amount_z_20d", "idio_vol_20d"]].isna().all().all()


def test_fail_on_missing_or_duplicate_benchmark_sessions(sample):
    raw, index = sample
    frame = build_features(raw)
    for bad in [index.drop(index.index[22]), pd.concat([index, index.iloc[-1:]]), index * 0]:
        with pytest.raises(ValueError, match="benchmark"):
            add_blocks(frame, bad)
