from types import SimpleNamespace

import pandas as pd
import pytest

from ashare_flow.backtest import simulate
from ashare_flow.config import Config
from ashare_flow.data import make_demo
from ashare_flow.industry_caps import Allocation, distribute
from ashare_flow.portfolio_study import CANDIDATES, FULL, MODES, align_cash, cadence, screen


def test_distribute_equalizes_unsaturated_names_or_leaves_cash():
    limits = {"A": 0.02, "B": 0.05, "C": 0.05, "D": 0.04}
    assert distribute(limits, 0.14) == pytest.approx({"A": 0.02, "B": 0.04, "C": 0.04, "D": 0.04})
    assert distribute(limits, 1) == limits
    assert distribute(limits, 0) == dict.fromkeys(limits, 0)
    assert distribute({}, 1) == {}


def test_capped_targets_quota_and_redistribution():
    quotes = {s: SimpleNamespace(industry="A" if s < 10 else str(s)) for s in range(30)}
    names = list(quotes)
    cfg = Config()
    a = Allocation("C20")
    w = a(1, names, quotes, 1, cfg)
    assert sum(w[s] for s in range(10)) == pytest.approx(0.2)
    assert a.gross[1] == pytest.approx(0.2 + 20 / 30)
    assert max(w.values()) == pytest.approx(1 / 30)
    b = Allocation("R20")
    v = b(1, names, quotes, 1, cfg)
    assert sum(v.values()) == pytest.approx(1)
    assert v[0] == pytest.approx(0.02)
    assert v[11] == pytest.approx(0.04)
    q = Allocation("Q20", matched=a.gross)
    assert sum(q(1, names, quotes, 1, cfg).values()) == pytest.approx(a.gross[1])
    assert sum(q(1, names, quotes, 0.45, cfg).values()) == pytest.approx(0.45)
    with pytest.raises(ValueError, match="reference"):
        Allocation("CR")


def test_relative_limit_and_realized_drift_use_last_known_weights():
    quotes = {s: SimpleNamespace(industry=f"unclassified_{s}") for s in "AB"}
    alloc = Allocation("CR", benchmark={1: {"unknown": 0.05}, 2: {"unknown": 0.8}})
    w = alloc(1, list("AB"), quotes, 1, Config(top_k=2, max_weight=0.5))
    assert w == pytest.approx({"A": 0.075, "B": 0.075})
    alloc.observe(2, {"A": 0.09, "B": 0.08}, quotes)
    assert alloc.closes[-1][2] == pytest.approx(0.02)


def test_budget_signal_used_only_at_next_open_and_invalid_sizing_rejected():
    panel = make_demo(5, 2)
    days = pd.DatetimeIndex(panel.date.unique())
    panel = panel.assign(
        open=10.0,
        close=10.0,
        adj_factor=1.0,
        can_buy=True,
        can_sell=True,
        eligible=True,
        industry="both",
    )
    scores = panel.loc[panel.date == days[0], ["date", "symbol"]].assign(score=[1.0, 0.0])
    cfg = Config(top_k=2, max_weight=0.5)
    daily, orders = simulate(panel, scores, cfg, allocation=Allocation("C15"))
    assert daily.iloc[0].exposure == 0
    assert orders.date.eq(days[1]).all()
    assert orders.quantity.tolist() == [7500, 7500]
    for value in [-0.1, 0.6, float("nan")]:
        with pytest.raises(ValueError, match="target weights"):
            simulate(
                panel, scores, cfg, allocation=lambda d, n, *args, v=value: dict.fromkeys(n, v)
            )
    with pytest.raises(ValueError, match="top-ups"):
        simulate(
            panel, scores, cfg, allocation=Allocation("C20"), restore_on=pd.Series(True, index=days)
        )


def test_alternate_weeks_keep_whole_cross_sections_and_initial_cash():
    dates = pd.bdate_range("2024-01-01", periods=5)
    scores = pd.DataFrame({"date": dates.repeat(2), "symbol": list("AB") * 5})
    assert cadence(scores, "W1").date.tolist() == dates[::2].repeat(2).tolist()
    assert cadence(scores, "W2").date.tolist() == dates[1::2].repeat(2).tolist()
    daily = pd.DataFrame(
        {
            "date": dates[1:],
            "equity": 900.0,
            "cash": 0.0,
            "exposure": 1.0,
            "drawdown": 0.1,
            "cap": 0.85,
            "halted": False,
        }
    )
    full = align_cash(daily, dates, 1000)
    assert full.iloc[0].cash == full.iloc[0].equity == 1000
    assert full.iloc[0].exposure == 0
    with pytest.raises(ValueError, match="misaligned"):
        align_cash(daily.drop(index=2), dates, 1000)


def test_gate_needs_both_phases_matched_budget_and_three_windows():
    def rules():
        return {
            n: {"net_return": 0.1 if n in CANDIDATES else 0.05, "max_drawdown": 0.21}
            for n in ["C0", "Q20", *CANDIDATES]
        }

    report = {w: {"arms": {"price_flow": {m: {"rules": rules()} for m in MODES}}} for w in FULL}
    assert all(x["pass"] for x in screen(report).values())
    report["holdout"]["arms"]["price_flow"]["base"]["rules"]["W2"]["net_return"] = 0.05
    report["original"]["arms"]["price_flow"]["double_slippage"]["rules"]["Q20"]["net_return"] = 0.11
    report["earlier"]["arms"]["price_flow"]["base"]["rules"]["R20"]["max_drawdown"] = 0.30
    results = screen(report)
    assert results["W1"]["pass"]
    assert not any(results[n]["pass"] for n in ("W2", "fortnightly", "C20", "R20"))


def test_replay_pads_concentration_and_charges_no_historical_fees_in_free_arm(tmp_path):
    from ashare_flow.backtest import quote_days
    from ashare_flow.policies import historical_fees
    from ashare_flow.portfolio_study import replay

    panel = make_demo(22, 8)
    panel.date = panel.date - pd.Timedelta(days=365 * 7)
    dates = pd.DatetimeIndex(panel.date.unique())
    scores = panel.loc[panel.date.isin(dates[[0, 5, 10, 15]]), ["date", "symbol"]].copy()
    scores["score"] = scores.groupby("date").cumcount()
    cfg = Config(top_k=3, max_weight=0.4)
    daily, orders = simulate(panel, scores, cfg, hold_rank=4, fee_schedule=historical_fees)
    old = tmp_path / "archive" / "base"
    old.mkdir(parents=True)
    daily.to_csv(old / "daily.csv", index=False)
    orders.to_csv(old / "orders.csv", index=False)
    result = replay(
        panel,
        tuple(quote_days(panel)),
        scores,
        cfg,
        4,
        None,
        old.parent,
        tmp_path / "result",
        "base",
    )
    w2 = pd.read_csv(tmp_path / "result" / "base" / "W2" / "concentration.csv")
    assert len(w2) == len(dates) and w2.largest.iloc[:5].eq(0).all()
    assert result["rules"]["W2"]["mean_close_sector"] == pytest.approx(w2.largest.mean())
    assert result["rules"]["free"]["cost_cny"] == 0
    assert result["rules"]["C0"]["cost_cny"] > 0
