import numpy as np
import pandas as pd
import pytest

from ashare_flow.sector_blocks import SECTORS, add_sectors


@pytest.fixture
def panel():
    dates = pd.bdate_range("2024-01-02", periods=25)
    snapshot = pd.DataFrame(
        {
            "symbol": list("ABCDE"),
            "industry": ["alpha", "alpha", "alpha", "unclassified_D", "alpha"],
            "eligible": [True, True, True, True, False],
            "ret_5d": [0.10, 0.03, -0.01, -0.14, 0.80],
            "ret_20d": [0.20, 0.09, 0.07, -0.16, 0.70],
            "flow_5d": [0.03, 0.09, -0.01, 0.20, 0.90],
            "flow_1d": [0.01, 0.05, 0.01, 0.50, 0.80],
        }
    )
    return pd.DataFrame({"date": dates}).merge(snapshot, how="cross")


def test_exclude_self_and_ineligible_peers_but_keep_unknown_in_market(panel):
    original = panel.copy()
    features = add_sectors(panel)
    pd.testing.assert_frame_equal(panel, original)
    pd.testing.assert_frame_equal(features[original.columns], original)
    assert list(features.columns[len(panel.columns) :]) == SECTORS["S4"]
    assert SECTORS["S4"] == SECTORS["S1"] + SECTORS["S2"] + SECTORS["S3"]
    rows = features.iloc[-5:].set_index("symbol")
    a = rows.loc["A"]
    # Only B and C are peers. D contributes to the market mean, E to neither.
    assert a.sector_excess_5d == pytest.approx(0.01 - (-0.04))
    assert a.sector_excess_20d == pytest.approx(0.08 - 0.0)
    assert a.sector_up_share_5d == 0.5
    assert a.sector_flow_5d == pytest.approx(0.04)
    assert a.sector_flow_20d == pytest.approx(0.03)
    assert a.sector_inflow_share_5d == 0.5
    assert a.joint_excess_5d == pytest.approx(0.05)
    assert a.joint_flow_5d == pytest.approx(0.03)
    assert a.joint_strength_5d == pytest.approx(0.05 * 0.03)
    assert rows.at["C", "joint_flow_5d"] < 0
    assert rows.at["C", "joint_strength_5d"] == 0
    assert rows.loc["D", SECTORS["S4"]].isna().all()
    changed = panel.copy()
    changed.loc[changed.symbol.eq("A"), ["ret_5d", "flow_1d", "flow_5d"]] = 0.6
    altered = add_sectors(changed).iloc[-5]
    for name in SECTORS["S1"] + SECTORS["S2"]:
        assert altered[name] == pytest.approx(a[name])


def test_valid_counts_are_independent_and_joint_signals_propagate_missing(panel):
    panel.loc[panel.symbol == "B", "flow_5d"] = np.nan
    panel.loc[panel.symbol == "A", "ret_20d"] = np.inf
    panel.loc[panel.symbol == "C", "ret_5d"] = 0.0
    rows = add_sectors(panel).iloc[-5:].set_index("symbol")
    assert rows.at["A", "sector_up_share_5d"] == 0.5
    assert rows.at["A", "sector_flow_20d"] == pytest.approx(0.03)
    assert rows.at["B", "sector_inflow_share_5d"] == 0.5
    assert np.isnan(rows.at["B", "sector_excess_20d"])
    assert np.isnan(rows.at["A", "sector_flow_5d"])
    assert np.isnan(rows.at["A", "sector_inflow_share_5d"])
    assert np.isnan(rows.at["B", "joint_strength_5d"])
    assert np.isnan(rows.at["C", "joint_flow_5d"])
    assert np.isnan(rows.at["C", "joint_strength_5d"])


def test_membership_uses_current_industry_and_history_follows_each_symbol(panel):
    last = panel.date.max()
    panel.loc[(panel.symbol == "B") & (panel.date < last), "industry"] = "beta"
    rows = add_sectors(panel)
    a = rows.loc[rows.symbol == "A"]
    assert a.iloc[:-1][SECTORS["S4"]].isna().all().all()
    assert a.iloc[-1].sector_flow_20d == pytest.approx(0.03)
    past = add_sectors(panel.loc[panel.date < last])
    pd.testing.assert_frame_equal(past, rows.loc[rows.date < last], check_exact=True)
    for value in ["unclassified", "unclassified_unknown", "", None]:
        unknown = add_sectors(panel.assign(industry=value))
        assert unknown[SECTORS["S4"]].isna().all().all()


@pytest.mark.parametrize("gap", ["missing", "omitted"])
def test_twenty_daily_observations_must_be_complete_and_consecutive(panel, gap):
    mask = panel.symbol.eq("B") & panel.date.eq(panel.date.unique()[4])
    if gap == "missing":
        panel.loc[mask, "flow_1d"] = np.nan
    else:
        panel = panel.loc[~mask]
    rows = add_sectors(panel)
    a = rows.loc[rows.symbol == "A"]
    assert a.iloc[:-1].sector_flow_20d.isna().all()
    assert a.iloc[-1].sector_flow_20d == pytest.approx(0.03)
    assert a.iloc[-2].sector_flow_5d == pytest.approx(0.04)


def test_price_only_history_and_invalid_order(panel):
    df = add_sectors(panel.assign(flow_1d=np.nan, flow_5d=np.nan))
    assert df[SECTORS["S2"]].isna().all().all()
    assert df.loc[df.symbol == "A", SECTORS["S1"]].notna().all().all()
    for malformed in (panel.iloc[::-1], pd.concat([panel, panel.tail(1)], ignore_index=True)):
        with pytest.raises(ValueError, match="unique symbol sessions"):
            add_sectors(malformed)
