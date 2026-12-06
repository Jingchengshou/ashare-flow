"""Software-only integration checks through V2 scoring, replay and ledger outputs."""

from dataclasses import replace

import pandas as pd

from ashare_flow import v2_study
from ashare_flow.backtest import simulate
from ashare_flow.config import Config
from ashare_flow.data import FLOWS, PRICES, make_demo
from ashare_flow.features import build_features
from ashare_flow.v2_models import common_schedule, label_panel_v2, walk_forward_v2
from ashare_flow.v2_study import evaluations


def _read_book(root, scenario, name):
    return pd.read_csv(
        root / scenario / f"{name}.csv", parse_dates=["date"], float_precision="round_trip"
    )


def _prefix(rows, date):
    return rows.loc[rows.date.le(date)].reset_index(drop=True)


def test_freeze_precedes_reserve_benchmark_check(tmp_path, monkeypatch):
    check = {"source": {"commit": "committed", "code_sha256": "model"}, "inputs": {}}
    v2_study.save_json(
        tmp_path / "development.json",
        {
            "selection_allowed": True,
            "selection": {"selected": None},
            "key": v2_study.training_key(check["source"], check["inputs"], "development"),
            "successful_model_window_runs": 52,
        },
    )
    inspected = []

    def inspect_reserve(*args, **kwargs):
        assert (tmp_path / "freeze.json").is_file()
        assert kwargs["include_reserve"]
        inspected.append(True)
        return {
            "source": check["source"],
            "inputs": {
                "reserve": {"status": "READY"},
                "qlib": {"status": "READY"},
                "benchmark": {"status": "BLOCKED"},
            },
        }

    monkeypatch.setattr(v2_study, "describe_run", inspect_reserve)
    args = (check, tmp_path / "v2.toml", {}, {}, tmp_path, Config(), True)
    assert v2_study.locked_test(*args, freeze_only=True)["status"] == "PASS"
    assert not inspected
    assert v2_study.locked_test(*args)["status"] == "BLOCKED"
    assert inspected
    assert not (tmp_path / "reserve").exists()


def test_execution_delay_retains_original_buffered_roster_after_holdings_change():
    dates = pd.bdate_range("2022-01-06", periods=7)
    panel = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"]).to_frame(
        index=False
    )
    panel = panel.assign(
        open=10.0,
        close=10.0,
        adj_factor=1.0,
        lot_size=1,
        eligible=True,
        can_buy=True,
        can_sell=True,
    )
    old_holdings = panel.symbol.eq("A") & panel.date.ge(dates[4])
    panel.loc[old_holdings, "adj_factor"] = 0.01
    # The A holding converts to less than one share and gets cashed out on the intervening day.
    convert = old_holdings & panel.date.eq(dates[4])
    panel.loc[convert, ["open", "close"]] = 1000.0
    panel.loc[convert, "eligible"] = False
    scores = pd.DataFrame(
        {
            "date": [dates[0], dates[0], dates[3], dates[3]],
            "symbol": ["A", "B", "A", "B"],
            "score": [2.0, 1.0, 1.0, 2.0],
        }
    )
    cfg = Config(initial_cash=1000, top_k=1, max_weight=0.5)
    _, standard = simulate(panel, scores, cfg, hold_rank=2)
    _, delayed = simulate(panel, scores, cfg, hold_rank=2, execution_delay_sessions=1)
    assert standard.iloc[0].date == dates[1]
    filled = delayed.loc[delayed.quantity.gt(0)]
    assert filled.date.tolist() == [dates[2], dates[5]]
    assert filled.symbol.tolist() == ["A", "A"]


def test_future_market_mutations_cannot_change_v2_cross_year_book(tmp_path_factory):
    panel = make_demo(n_days=175, n_symbols=12)
    panel["date"] -= pd.offsets.BDay(110)
    dates = pd.DatetimeIndex(panel.date.unique())
    cutoff = dates[134]
    assert cutoff.year == 2022
    cfg = Config(train_days=25, top_k=4, max_weight=0.24)
    schedule = common_schedule(dates, train_days=cfg.train_days, horizons=(5, 20))
    assert schedule.signals[0].year == 2021

    different = panel.copy()
    altered = panel.date.gt(cutoff)
    different.loc[altered, PRICES] *= 2.0
    different.loc[altered, FLOWS] *= 0.2
    different.loc[panel.date.gt(cutoff) & panel.symbol.eq("DEMO0003"), "eligible"] = False

    sample_index = pd.Series(range(100, 100 + len(dates)), index=dates, dtype=float)
    runs = {}
    for data, name in ((panel, "a"), (different, "b")):
        label_frame = label_panel_v2(build_features(data), dates)
        h5, fits5 = walk_forward_v2(label_frame, dates, cfg, True, schedule=schedule)
        h20, fits20 = walk_forward_v2(
            label_frame, dates, replace(cfg, horizon=20), True, schedule=schedule
        )
        pd.testing.assert_frame_equal(h5[["date", "symbol"]], h20[["date", "symbol"]])
        assert [f["refit_date"] for f in fits5] == [f["refit_date"] for f in fits20]
        root = tmp_path_factory.mktemp(name)
        result, equities, _ = evaluations(
            data, h20, cfg, "B2", sample_index, root, scenarios=("5", "delay"), reconstruct=True
        )
        assert result["5"]["independent_reconstruction"] == "PASS"
        runs[name] = {"root": root, "h5": h5, "h20": h20, "equities": equities}

    baseline, revised = runs.values()
    for horizon in ("h5", "h20"):
        pd.testing.assert_frame_equal(
            _prefix(baseline[horizon], cutoff), _prefix(revised[horizon], cutoff)
        )
        assert len(baseline[horizon]) > len(revised[horizon])

    for scenario in ("5", "delay"):
        for name in ("daily", "orders"):
            old, new = (_read_book(run["root"], scenario, name) for run in runs.values())
            pd.testing.assert_frame_equal(_prefix(old, cutoff), _prefix(new, cutoff))
        assert (
            not baseline["equities"][scenario]
            .loc[cutoff:]
            .equals(revised["equities"][scenario].loc[cutoff:])
        )

    original = _read_book(baseline["root"], "5", "daily")
    positions = _read_book(baseline["root"], "5", "closing-positions")
    year_end = pd.Timestamp("2021-12-31")
    year_open = pd.Timestamp("2022-01-03")
    assert original.set_index("date").loc[year_open, "exposure"] > 0
    assert set(positions.loc[positions.date.eq(year_end), "symbol"]) & set(
        positions.loc[positions.date.eq(year_open), "symbol"]
    )
    pd.testing.assert_frame_equal(
        _prefix(positions, cutoff),
        _prefix(_read_book(revised["root"], "5", "closing-positions"), cutoff),
    )
