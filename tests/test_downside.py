from copy import deepcopy

import pandas as pd
import pytest

from ashare_flow.config import Config
from ashare_flow.data import make_demo
from ashare_flow.downside import RULES, EntryPolicy, add_risk, high_risk
from ashare_flow.downside_study import QUALITY, entry_stats, screen
from ashare_flow.features import build_features
from ashare_flow.model import label_panel, walk_forward
from ashare_flow.objectives import relevance


def test_daily_negative_tail_and_tie_order():
    frame = pd.DataFrame(
        {"symbol": list("ABCDEFGHIJKAB"), "target": [0, 0, 0] + [1] * 8 + [2, 1]},
        index=[1] * 11 + [2] * 2,
    )
    assert (relevance(frame, ascending=True) == 3).nonzero()[0].tolist() == [0, 1, 12]
    risks = pd.DataFrame(
        {"date": [1] * 6, "symbol": list("FBACDE"), "risk": [0.8, 0.7, 0.7, 0.2, 0.3, 0.5]}
    )
    assert high_risk(risks) == {1: {"F", "A"}}


def test_downside_is_point_in_time_and_aligned():
    cfg = Config(train_days=40, refit_weeks=2, top_k=3)
    frame = label_panel(build_features(make_demo(112, 12)), 5)
    frozen = walk_forward(frame, cfg, True)
    scores = add_risk(frozen, frame, cfg, True)
    pd.testing.assert_frame_equal(frozen, scores.drop(columns="risk"))
    assert scores.risk.between(0, 1).all()
    cutoff = scores.date.unique()[4]
    frame.loc[frame.label_end > cutoff, "target"] *= -100
    frame.loc[frame.date > cutoff, "ret_1d"] = 100
    changed = add_risk(frozen, frame, cfg, True)
    prefix = scores.date <= cutoff
    pd.testing.assert_frame_equal(scores[prefix], changed[prefix], check_exact=True)
    with pytest.raises(ValueError, match="cutoffs"):
        add_risk(frozen.iloc[1:].reset_index(drop=True), frame, cfg, True)


@pytest.mark.parametrize("rule", ["D1", "D3"])
def test_filter_retains_incumbents_and_does_not_backfill(rule):
    cfg = Config(top_k=4)
    policy = EntryPolicy(rule, 6, {1: {"A", "F"}})
    assert policy(1, list("ABCDEFG"), {"F": 100}, 1, 1, cfg) == list("BCF")
    assert policy.entries[1] == list("BC")
    assert policy.matched[1] == list("AB")
    assert policy.log().accepted.tolist() == [False, True, True]


def test_quota_caps_only_new_positions_and_keeps_own_buffer():
    cfg = Config(top_k=3)
    policy = EntryPolicy("D4", 5, {}, {1: 1, 2: 0, 3: 3})
    pool = list("ABCDEF")
    assert policy(1, pool, {"D": 100}, 1, 1, cfg) == list("AD")
    assert policy(2, pool, {"D": 100}, 1, 1, cfg) == ["D"]
    assert policy(3, pool, {"D": 100, "E": 100}, 1, 1, cfg) == list("ADE")
    assert policy.entries[3] == ["A"]
    with pytest.raises(ValueError, match="quotas"):
        EntryPolicy("D4", 5, {})


def test_quality_weighted_by_names_not_weeks():
    frame = pd.DataFrame({"entries": [0, 1, 3], **{k: [None, 1.0, 0.0] for k in QUALITY}})
    assert entry_stats(frame) == {"entries": 4, **dict.fromkeys(QUALITY, 0.25)}
    with pytest.raises(ValueError, match="No mature"):
        entry_stats(frame.iloc[:1])


def test_screen_requires_both_control_types_and_both_windows():
    quality = {"mean_excess": 0.01, "bottom_rate": 0.08}
    ref = {"mean_excess": 0.0, "bottom_rate": 0.1}
    rules = {
        k: {"quality": quality.copy(), "net_return": 0.12, "max_drawdown": 0.22} for k in RULES
    }
    rules["D0"].update(net_return=0.08, quality=ref)
    rules["D1"]["matched"] = ref.copy()
    rules["D4"]["net_return"] = 0.10
    arm = {m: {"rules": deepcopy(rules)} for m in ("base", "double_slippage")}
    report = {w: {"arms": {"price_flow": deepcopy(arm)}} for w in ("earlier", "original")}
    assert all(item["retain"] for item in screen(report).values())
    earlier = report["earlier"]["arms"]["price_flow"]
    earlier["double_slippage"]["rules"]["D4"]["net_return"] = 0.12
    earlier["base"]["rules"]["D2"]["quality"]["bottom_rate"] = 0.1
    report["original"]["arms"]["price_flow"]["base"]["rules"]["D3"]["max_drawdown"] = 0.30
    assert not any(item["retain"] for item in screen(report).values())
    earlier["double_slippage"]["rules"]["D4"]["net_return"] = 0.1
    earlier["base"]["rules"]["D1"]["matched"]["mean_excess"] = 0.01
    assert not screen(report)["D1"]["retain"]
