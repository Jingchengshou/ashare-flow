from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from ashare_flow.data import FLOWS
from ashare_flow.extension import CUTOFF, END, extend_panel


@pytest.fixture
def overlap(tmp_path):
    """The first fresh day changes membership, tradable the following session."""
    old, new = "600001.SH", "600002.SH"
    dates = pd.bdate_range(end=CUTOFF, periods=21).append(pd.DatetimeIndex(["2026-06-15", END]))
    n = len(dates)
    panel = pd.DataFrame(
        {
            "date": dates[:-2],
            "symbol": old,
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "amount": 100000.0,
            "industry": "801010.SI",
            "eligible": True,
            "can_buy": True,
            "can_sell": True,
            "lot_size": 100,
            "adj_factor": 1.0,
        }
    )
    panel[FLOWS] = 100.0
    path = tmp_path / "quotes.zip"
    with ZipFile(path, "w") as z:
        z.writestr("cn_data/calendars/day.txt", "\n".join(dates.strftime("%Y-%m-%d")))
        members = [f"300{i:03d}.SZ 2020-01-01 2099-12-31" for i in range(299)]
        members += [f"{old} 2020-01-01 2026-06-12", f"{new} 2026-06-15 2099-12-31"]
        z.writestr("cn_data/instruments/csi300.txt", "\n".join(members))
        z.writestr("cn_data/instruments/st.txt", "")
        z.writestr(
            "cn_data/industry/801010.SI.txt",
            "\n".join(f"{s} 2020-01-01 2099-12-31" for s in (old, new)),
        )
        for symbol in [old, new]:
            for field, value in {
                "open": 10,
                "close": 10,
                "high": 10,
                "low": 10,
                "up_limit": 11,
                "down_limit": 9,
                "factor": 1,
                "volume": 100,
                "vwap": 10,
            }.items():
                values = np.array([0] + [value] * n, dtype="<f4")
                if symbol == old:
                    values[-1] = np.nan
                if symbol == new and field == "up_limit":
                    values[-1] = 10
                z.writestr(f"cn_data/features/{symbol}/{field}.day.bin", values.tobytes())
    return panel, path


def test_extension_lagged_membership_preserves_history_and_missing_flows(overlap):
    panel, path = overlap
    result, audit = extend_panel(panel, path)
    original = result[(result.date <= CUTOFF) & (result.symbol == "600001.SH")]
    pd.testing.assert_frame_equal(original.reset_index(drop=True), panel)
    fresh = result[result.date > CUTOFF]
    assert fresh.loc[fresh.eligible, "symbol"].tolist() == ["600001.SH", "600002.SH"]
    assert fresh[FLOWS].isna().all().all()
    assert not result.loc[
        (result.date <= CUTOFF) & (result.symbol == "600002.SH"), "eligible"
    ].any()
    last = fresh[fresh.date == END].set_index("symbol")
    assert not last.can_buy.any()
    assert last.at["600001.SH", "amount"] == 0 and last.at["600001.SH", "close"] == 10
    assert audit["overlap_bars"] == 21 and audit["new_symbols"] == 1


def test_extension_rejects_wrong_turnover_units(overlap):
    panel, path = overlap
    panel["amount"] /= 1000
    with pytest.raises(ValueError, match="Turnover unit"):
        extend_panel(panel, path)


def test_extension_rejects_changed_prices(overlap):
    panel, path = overlap
    panel.iloc[-1, panel.columns.get_loc("close")] += 0.01
    with pytest.raises(ValueError, match="prices or adjustment"):
        extend_panel(panel, path)
