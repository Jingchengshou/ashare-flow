"""Software fixtures for V2 calendar, maturity, and checkpoint boundaries."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ashare_flow.config import Config
from ashare_flow.features import BASE_FEATURES, FLOW_FEATURES
from ashare_flow.model import label_panel, walk_forward
from ashare_flow.v2_models import common_schedule, fuse_horizons, label_panel_v2, walk_forward_v2


@pytest.fixture
def research_panel():
    dates = pd.bdate_range("2020-08-03", periods=145).delete(15)
    panel = pd.MultiIndex.from_product(
        [dates, [f"000{i:03d}.SZ" for i in range(10)]], names=["date", "symbol"]
    ).to_frame(index=False)
    day = panel.groupby("symbol").cumcount()
    symbol_number = panel.groupby("date").cumcount()
    panel["open"] = (10 + symbol_number) * np.exp((day + 1) * symbol_number / 1000)
    panel["adj_factor"] = 1.0
    panel["eligible"] = True
    panel["can_buy"] = True
    panel["can_sell"] = True
    for i, name in enumerate(BASE_FEATURES + FLOW_FEATURES):
        panel[name] = (np.sin(day / (i + 1)) + symbol_number).where(day >= 20)
    panel.loc[panel.symbol.eq("000002.SZ"), "flow_1d"] = np.nan
    return panel, dates


def test_twenty_day_label_uses_exchange_sessions_and_signal_date_pool(research_panel):
    panel, dates = research_panel
    start = dates[7]
    symbol = "000000.SZ"
    suspended = panel.symbol.eq(symbol) & panel.date.eq(dates[8])
    panel.loc[suspended, ["can_buy", "can_sell", "eligible"]] = False
    exit_row = panel.symbol.eq(symbol) & panel.date.eq(dates[28])
    panel.loc[exit_row, "eligible"] = False
    panel.loc[exit_row, "adj_factor"] = 2.0

    labeled = label_panel_v2(panel, dates)
    day = labeled.loc[labeled.date.eq(start)].set_index("symbol")
    prices = (panel.open * panel.adj_factor).groupby([panel.date, panel.symbol]).first()
    raw = prices.loc[dates[28]] / prices.loc[dates[8]] - 1
    assert day.at[symbol, "label_end_h20"] == dates[28]
    assert day.at[symbol, "target_h20"] == pytest.approx(raw[symbol] - raw.mean())
    last = labeled.loc[labeled.date.eq(dates[-20])]
    assert last.target_h20.isna().all() and last.label_end_h20.isna().all()


def test_missing_calendar_rows_fail_instead_of_crossing_gap(research_panel):
    panel, dates = research_panel
    omit = panel.date.eq(dates[32])
    with pytest.raises(ValueError, match="exchange calendar"):
        label_panel_v2(panel.loc[~omit], dates)
    with pytest.raises(ValueError, match="Missing post-listing sessions"):
        label_panel_v2(panel.loc[~(omit & panel.symbol.eq("000001.SZ"))], dates)
    newly_listed = panel.symbol.eq("000001.SZ") & panel.date.lt(dates[28])
    assert len(label_panel_v2(panel.loc[~newly_listed], dates)) == (~newly_listed).sum()


def test_common_phase_and_common_label_cutoff_are_independent_controls(research_panel):
    panel, dates = research_panel
    frame = label_panel_v2(panel, dates)
    cfg = Config(train_days=20)
    schedule = common_schedule(dates, train_days=cfg.train_days, horizons=(5, 10, 20))
    h5, early = walk_forward_v2(frame, dates, cfg, True, schedule=schedule)
    h20, long = walk_forward_v2(frame, dates, replace(cfg, horizon=20), True, schedule=schedule)
    aligned, common = walk_forward_v2(
        frame, dates, cfg, True, schedule=schedule, common_training_horizon=20
    )
    pd.testing.assert_frame_equal(h5[["date", "symbol"]], h20[["date", "symbol"]])
    pd.testing.assert_frame_equal(h5[["date", "symbol"]], aligned[["date", "symbol"]])
    assert early[0]["training_last"] > long[0]["training_last"]
    assert list(schedule.refits) == list(schedule.signals[::4])
    for regular, fixed, longer in zip(early, common, long, strict=True):
        assert regular["refit_date"] == fixed["refit_date"] == longer["refit_date"]
        assert regular["last_label_end"] == longer["last_label_end"] == regular["refit_date"]
        assert fixed["training_first"] == longer["training_first"]
        assert fixed["training_last"] == longer["training_last"]
        assert fixed["last_label_end"] < fixed["refit_date"]


def test_h5_matches_original_when_explicit_schedule_matches_original_phase(research_panel):
    panel, dates = research_panel
    cfg = Config(train_days=20)
    baseline = walk_forward(label_panel(panel, cfg.horizon), cfg, True, block="S0")
    schedule = common_schedule(dates, train_days=cfg.train_days, horizons=(5,))
    scores, _ = walk_forward_v2(label_panel_v2(panel, dates), dates, cfg, True, schedule=schedule)
    pd.testing.assert_frame_equal(scores, baseline)


def test_mutating_future_features_and_realized_returns_preserves_past_scores(research_panel):
    panel, dates = research_panel
    cfg = Config(train_days=30, horizon=20)
    schedule = common_schedule(dates, train_days=cfg.train_days, horizons=(20,))
    cutoff = schedule.signals[5]
    baseline, _ = walk_forward_v2(label_panel_v2(panel, dates), dates, cfg, True, schedule=schedule)
    changed = panel.date.gt(cutoff) & panel.symbol.eq("000003.SZ")
    panel.loc[changed, "open"] *= 2
    panel.loc[changed, BASE_FEATURES + FLOW_FEATURES] *= -100
    panel.loc[changed, "eligible"] = False
    recalculated, _ = walk_forward_v2(
        label_panel_v2(panel, dates), dates, cfg, True, schedule=schedule
    )
    pd.testing.assert_frame_equal(
        baseline.loc[baseline.date.le(cutoff)], recalculated.loc[recalculated.date.le(cutoff)]
    )


def test_checkpoints_resume_and_verify_model_integrity(
    research_panel, tmp_path_factory, monkeypatch
):
    panel, dates = research_panel
    cfg = Config(train_days=20, horizon=10)
    schedule = common_schedule(dates, train_days=cfg.train_days, horizons=(10,))
    labeled = label_panel_v2(panel, dates)
    checkpoints = tmp_path_factory.mktemp("models")
    kwargs = {"schedule": schedule, "checkpoints": checkpoints, "fingerprint": "manifest+commit"}
    original, log = walk_forward_v2(labeled, dates, cfg, True, **kwargs)

    def unexpected_fit(*args):
        pytest.fail("Refit was repeated despite complete validated checkpoints")

    monkeypatch.setattr("ashare_flow.v2_models._fit", unexpected_fit)
    restored, restored_log = walk_forward_v2(labeled, dates, cfg, True, resume=True, **kwargs)
    pd.testing.assert_frame_equal(restored, original)
    assert log == restored_log
    with pytest.raises(ValueError, match="provenance"):
        walk_forward_v2(
            labeled, dates, cfg, True, resume=True, **{**kwargs, "fingerprint": "changed manifest"}
        )

    model = checkpoints / log[0]["refit_date"] / "global.txt"
    model.write_bytes(model.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="file hash"):
        walk_forward_v2(labeled, dates, cfg, True, resume=True, **kwargs)


def test_expert_falls_back_when_there_are_too_few_training_days(research_panel):
    panel, dates = research_panel
    cfg = Config(train_days=20)
    schedule = common_schedule(dates, train_days=cfg.train_days, horizons=(5,))
    frame = label_panel_v2(panel, dates)
    global_scores, _ = walk_forward_v2(frame, dates, cfg, False, schedule=schedule)
    states = pd.Series("weak", index=dates)
    expert_scores, records = walk_forward_v2(
        frame, dates, cfg, False, schedule=schedule, states=states
    )
    pd.testing.assert_frame_equal(global_scores, expert_scores)
    assert sum(row["fallback_signal_weeks"] for row in records) == len(schedule.signals)
    assert all(not row["expert_stats"]["weak"]["trained"] for row in records)

    states.loc[schedule.signals[0]] = "strong"
    _, trained = walk_forward_v2(
        frame, dates, cfg, False, schedule=schedule, states=states, min_expert_days=12
    )
    assert trained[0]["expert_stats"]["weak"]["trained"]
    assert trained[0]["fallback_signal_weeks"] == 1


@pytest.mark.parametrize("algorithm, suffix", [("xgboost", "json"), ("catboost", "cbm")])
def test_optional_regressors_keep_missing_flow_and_save_native_model(
    research_panel, tmp_path_factory, algorithm, suffix
):
    pytest.importorskip(algorithm)
    panel, dates = research_panel
    cfg = Config(train_days=20, horizon=10)
    schedule = common_schedule(dates, train_days=cfg.train_days, horizons=(10,), end=dates[65])
    scores, logs = walk_forward_v2(
        label_panel_v2(panel, dates),
        dates,
        cfg,
        True,
        schedule=schedule,
        algorithm=algorithm,
        checkpoints=tmp_path_factory.mktemp(algorithm),
        fingerprint="software-fixture",
    )
    assert np.isfinite(scores.score).all()
    assert "000002.SZ" in scores.symbol.unique()
    assert all(f"global.{suffix}" in log["files"] for log in logs)


def test_fusion_ranks_average_ties_and_aligns_by_candidate():
    date = pd.Timestamp("2024-03-01")
    h5 = pd.DataFrame({"date": [date] * 4, "symbol": list("ABCD"), "score": [3, 2, 2, 1]})
    h5["trained_through"] = date
    h10 = h5.assign(score=[3, 1, 1, 2], trained_through=date - pd.Timedelta(days=1))
    fused = fuse_horizons(h5, h10.iloc[::-1])
    assert fused.symbol.tolist() == list("ABCD")
    assert fused.score.tolist() == [1, 0.5, 0.5, 0.5]
    assert fused.trained_through.eq(date).all()
    with pytest.raises(ValueError, match="matching candidate"):
        fuse_horizons(h5, h10.iloc[:3])
