import json
from pathlib import Path

import pandas as pd
import pytest

from ashare_flow.cli import main, run_experiment
from ashare_flow.config import Config
from ashare_flow.data import make_demo
from ashare_flow.features import build_features
from ashare_flow.model import label_panel, walk_forward


def test_label_alignment_and_pool():
    panel = make_demo(50, 4)
    panel.loc[0, "eligible"] = False
    frame = label_panel(build_features(panel), 5)
    raw = panel.open.to_numpy().reshape(-1, 4)
    expected = raw[6] / raw[1] - 1
    assert pd.isna(frame.target[0])
    assert frame.target[1] == pytest.approx(expected[1] - expected[1:].mean())
    assert frame.label_end[1] == panel.date[24]
    assert frame.tail(24).target.isna().all()


def test_new_prices_cannot_change_historical_scores():
    cfg = Config(train_days=40, refit_weeks=1)
    panel = make_demo(110, 8)

    def score(data):
        return walk_forward(label_panel(build_features(data), 5), cfg, True)

    first = score(panel)
    cutoff = first.date.unique()[2]
    panel.loc[panel.date > cutoff, ["open", "high", "low", "close"]] *= 3
    second = score(panel)
    assert (first.trained_through <= first.date).all()
    pd.testing.assert_frame_equal(first[first.date <= cutoff], second[second.date <= cutoff])


def test_csv_experiment(tmp_path):
    cfg = tmp_path / "test.toml"
    cfg.write_text("train_days=40\ntop_k=3\nmax_weight=0.4\n")
    csv = tmp_path / "demo.csv"
    make_demo(115, 9).to_csv(csv, index=False)
    dest = tmp_path / "run"
    main(["--csv", str(csv), "--config", str(cfg), "--out", str(dest)])
    result = json.loads((dest / "summary.json").read_text())
    assert result["source"] == "user_csv"
    assert set(result["results"]) == {"price", "price_flow"}
    for arm, r in result["results"].items():
        assert r["ic_weeks"] > 0 and r["filled_orders"] > 0
        assert len(list((dest / arm).glob("*.csv"))) == 4
    left, right = [pd.read_csv(dest / arm / "scores.csv") for arm in result["results"]]
    pd.testing.assert_frame_equal(left.drop(columns="score"), right.drop(columns="score"))
    with pytest.raises(ValueError, match="empty output"):
        run_experiment(make_demo(115, 9), Config(), dest, "synthetic")


def test_defaults_and_invalid_settings():
    assert Config.load(Path(__file__).parents[1] / "configs/research.toml") == Config()
    for kwargs in [{"drawdown_limit": 30}, {"top_k": 0}, {"train_days": 1.5}, {"stamp_tax": -1}]:
        with pytest.raises(ValueError):
            Config(**kwargs)
