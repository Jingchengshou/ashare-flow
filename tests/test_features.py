"""Checks for causality, data gaps, split adjustment and order-flow definitions."""

import numpy as np
import pandas as pd

from ashare_flow.features import BASE_FEATURES, FLOW_FEATURES, build_features


def _panel():
    days = pd.bdate_range("2020-01-01", periods=40)
    i = np.repeat(np.arange(len(days)), 4)
    j = np.tile(np.arange(4), len(days))
    close = 10 + j + i * 0.05 + 0.02 * np.sin(i)
    return pd.DataFrame(
        {
            "date": days[i],
            "symbol": np.array(list("ABCD"))[j],
            "industry": np.where(j == 3, "tech", "bank"),
            "eligible": j != 2,
            "close": close,
            "high": close + 0.3,
            "low": close - 0.2,
            "adj_factor": 1.0,
            "amount": 1000.0,
            "buy_lg_amount": 200.0 + 10 * j + 5 * (i % 7),
            "sell_lg_amount": 210.0,
            "buy_elg_amount": 50.0,
            "sell_elg_amount": 50.0,
        }
    )


def test_future_rows_cannot_change_prior_features():
    data = _panel().sample(frac=1, random_state=66)
    cutoff = data.date.max() - pd.Timedelta(days=10)
    short = build_features(data[data.date <= cutoff])
    full = build_features(data)
    pd.testing.assert_frame_equal(short, full[full.date <= cutoff])
    pd.testing.assert_frame_equal(full[data.columns], _panel())
    assert short[BASE_FEATURES + FLOW_FEATURES].notna().any().all()


def test_peer_excludes_self_and_ineligible_symbols():
    out = build_features(_panel()).iloc[:4].set_index("symbol")
    np.testing.assert_allclose(out.flow_1d, [-0.01, 0, 0.01, 0.02])
    np.testing.assert_allclose(out.peer_flow_1d, [0, -0.01, -0.005, np.nan])


def test_missing_order_data_is_not_a_neutral_trade():
    data = _panel()
    data.loc[4 * 23, "buy_lg_amount"] = np.nan
    data.loc[4 * 32, "amount"] = 0
    a = build_features(data).query("symbol == 'A'").reset_index(drop=True)
    assert a.loc[[23, 32], "flow_1d"].isna().all()
    assert a.loc[23:27, ["flow_5d", "flow_positive_5d"]].isna().all().all()
    assert pd.notna(a.loc[28, "flow_positive_5d"])
    assert a.loc[23, "ret_1d"] == build_features(_panel()).loc[4 * 23, "ret_1d"]


def test_previous_window_ols_matches_direct_fit_and_uses_adjusted_price():
    data = _panel()
    data.loc[4 * 30 :, ["high", "low", "close"]] *= 0.5
    data.loc[4 * 30 :, "adj_factor"] *= 2
    out = build_features(data)
    np.testing.assert_allclose(out.ret_1d, build_features(_panel()).ret_1d)
    a = out.query("symbol == 'A'").reset_index(drop=True)
    prior = a.iloc[10:30]
    slope, intercept = np.polyfit(prior.flow_1d, prior.ret_1d, 1)
    expected = a.ret_1d[30] - intercept - slope * a.flow_1d[30]
    np.testing.assert_allclose(a.flow_impact_resid[30], expected, atol=1e-12)
    assert a.flow_impact_resid.iloc[:21].isna().all()
