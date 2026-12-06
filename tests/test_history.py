import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from ashare_flow.config import Config
from ashare_flow.data import make_demo
from ashare_flow.history import _exchange, _membership, _reference
from ashare_flow.study import delay, study


def test_lag_snapshot_and_filter_boards():
    snapshots = pd.DataFrame(
        {
            "trade_date": [20231229, 20240103, 20240103],
            "con_code": ["000001.SZ", "600519.SH", "688001.SH"],
        }
    )
    days = pd.bdate_range("2024-01-02", periods=3)
    active = _membership(snapshots, days)
    assert list(active) == ["000001.SZ", "600519.SH"]
    assert active["600519.SH"].tolist() == [False, False, True]
    assert active["000001.SZ"].tolist() == [True, True, False]
    with pytest.raises(ValueError, match="stale"):
        _membership(snapshots, days + pd.Timedelta(days=60))


def test_reference_calendar_offset_and_classification(tmp_path):
    path = tmp_path / "sample.zip"
    with ZipFile(path, "w") as z:
        z.writestr("cn_data/calendars/day.txt", "2024-01-02\n2024-01-03\n2024-01-04")
        z.writestr("cn_data/instruments/st.txt", "A\t2024-01-04\t2024-01-04")
        z.writestr("cn_data/industry/801780.SI.txt", "A\t2024-01-03\t2024-01-04")
        for field in ["open", "close", "up_limit", "down_limit", "factor"]:
            z.writestr(
                f"cn_data/features/A/{field}.day.bin", np.array([1, 9, 10], dtype="<f4").tobytes()
            )
    with ZipFile(path) as z:
        ref = _reference(z, pd.bdate_range("2024-01-02", periods=3), ["A"])
    assert np.isnan(ref.open.iloc[0])
    assert ref.close.iloc[1:].tolist() == [9, 10]
    assert ref.st.tolist() == [False, False, True]
    assert ref.industry.iloc[-1] == "801780.SI"


def test_exchange_links_value_without_future_reentry():
    panel = make_demo(6, 2).set_index(["date", "symbol"])
    old, new = panel.index.levels[1]
    day = panel.index.levels[0][2]
    prior = panel.loc[(day, new), "open"]
    _exchange(panel, old, day, new, 0.62)
    claim = panel.xs(old, level=1).loc[day:]
    assert not claim.eligible.any() and not claim.can_buy.any()
    assert claim.open.iloc[0] * claim.adj_factor.iloc[0] == pytest.approx(0.62 * prior)


def test_study_stress_and_alignment(tmp_path):
    panel = make_demo(110, 8)
    dates = pd.DatetimeIndex(panel.date.unique())
    cfg = Config(train_days=40, top_k=3, max_weight=0.4)
    index = pd.Series(100.0, index=dates)
    report = study(panel, index, cfg, tmp_path / "run", {}, start=dates[0])
    assert set(report["metrics"]) == {"price", "price_flow", "pool_equal", "csi300"}
    assert report["metrics"]["csi300"]["net_return"] == 0
    assert all(set(case) == {"price", "price_flow"} for case in report["stress"].values())
    assert json.loads((tmp_path / "run/study.json").read_text()) == report
    scores = pd.DataFrame({"date": [dates[4]], "symbol": ["A"], "score": [1.0]})
    assert delay(scores, dates).date.iloc[0] == dates[5]
    assert scores.date.iloc[0] == dates[4]
