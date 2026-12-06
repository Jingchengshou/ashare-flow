"""Software-only tests for V2.8 phase calendars and as-of training."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ashare_flow.config import Config
from ashare_flow.features import BASE_FEATURES, FLOW_FEATURES
from ashare_flow.v2_models import common_schedule, label_panel_v2, walk_forward_v2
from ashare_flow.v28_phase import _verify_refits, _verify_scores, phase_schedules, scope_digest


@pytest.fixture
def phased_panel():
    calendar = pd.bdate_range("2019-01-02", periods=332).delete([5, 301, 322])
    anchor = common_schedule(calendar, train_days=252, horizons=(5,)).signals[0]
    panel = pd.MultiIndex.from_product([calendar, list("ABCDEFGHIJ")], names=["date", "symbol"])
    panel = panel.to_frame(index=False)
    days = panel.groupby("symbol").cumcount()
    symbols = panel.groupby("date").cumcount()
    panel["open"] = (10 + symbols) * np.exp((days + 1) * symbols / 1000)
    panel["adj_factor"] = 1.0
    panel["eligible"] = True
    for offset, name in enumerate(BASE_FEATURES + FLOW_FEATURES):
        panel[name] = (np.sin(days / (offset + 1)) + symbols).where(days >= 20)
    return panel, calendar, anchor


def test_four_phases_share_future_trade_calendar_and_keep_distinct_refits(phased_panel):
    _, calendar, anchor = phased_panel
    schedules = phase_schedules(calendar, anchor=anchor)
    base = schedules[0].signals
    assert set(schedules) == {0, 1, 2, 3}
    for phase, schedule in schedules.items():
        assert schedule.signals.equals(base[phase:])
        assert schedule.refits.equals(base[phase::4])
        assert len(schedule.refits.intersection(schedules[(phase + 1) % 4].refits)) == 0
    assert schedules[3].signals.equals(base[3:])
    assert base[3] == schedules[3].refits[0]
    assert all(schedules[3].signals.isin(schedule.signals).all() for schedule in schedules.values())
    expected_week_closes = pd.Series(calendar).groupby(calendar.to_period("W-FRI")).last().iloc[:-1]
    assert list(base) == expected_week_closes.loc[expected_week_closes.ge(anchor)].tolist()
    non_week_close = next(day for day in calendar if day.weekday() == 0 and day > anchor)
    with pytest.raises(ValueError, match="Registered V2 anchor"):
        phase_schedules(calendar, anchor=non_week_close)


def test_one_phase_shares_candidates_and_ignores_future_rows(phased_panel):
    panel, calendar, anchor = phased_panel
    schedule = phase_schedules(calendar, anchor=anchor)[2]
    frame = label_panel_v2(panel, calendar, horizons=(5,))
    short = Config(train_days=126)
    long = replace(short, train_days=252)
    left, short_refits = walk_forward_v2(frame, calendar, short, True, schedule=schedule)
    right, long_refits = walk_forward_v2(frame, calendar, long, True, schedule=schedule)
    _verify_scores(right, left[["date", "symbol"]])
    _verify_refits(short_refits, calendar, schedule, short.train_days)
    _verify_refits(long_refits, calendar, schedule, long.train_days)
    for a, b in zip(short_refits, long_refits, strict=True):
        assert a["refit_date"] == b["refit_date"]
        assert a["training_last"] == b["training_last"]
        assert a["last_label_end"] == b["last_label_end"]
        assert a["training_first"] > b["training_first"]

    cutoff = schedule.signals[3]
    future = panel.date.gt(cutoff) & panel.symbol.eq("B")
    panel.loc[future, "open"] *= 8
    panel.loc[future, BASE_FEATURES + FLOW_FEATURES] = 500
    panel.loc[future, "eligible"] = False
    changed, _ = walk_forward_v2(
        label_panel_v2(panel, calendar, horizons=(5,)), calendar, long, True, schedule=schedule
    )
    pd.testing.assert_frame_equal(
        right.loc[right.date.le(cutoff)], changed.loc[changed.date.le(cutoff)]
    )

    wrong = [dict(row) for row in long_refits]
    wrong[0]["last_label_end"] = str((schedule.refits[0] + pd.Timedelta(days=1)).date())
    with pytest.raises(ValueError, match="Unverified training window"):
        _verify_refits(wrong, calendar, schedule, long.train_days)
    with pytest.raises(ValueError, match="Score candidates"):
        _verify_scores(right.iloc[1:], left[["date", "symbol"]])


def test_digest_requires_all_point_in_time_inputs():
    inputs = {
        key: {"status": "READY", "digest": key}
        for key in ("holdout", "earlier", "course", "qlib", "benchmark")
    }
    stamp = scope_digest(inputs)
    inputs["reserve"] = {"status": "NOT_RUN"}
    assert scope_digest(inputs) == stamp
    inputs["earlier"] = {"status": "NOT_RUN"}
    with pytest.raises(FileNotFoundError, match="earlier"):
        scope_digest(inputs)
