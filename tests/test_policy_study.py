import pandas as pd
import pytest

from ashare_flow.backtest import quote_days, simulate
from ashare_flow.config import Config
from ashare_flow.policies import volatility_ranks
from ashare_flow.policy_study import scenario


def test_policy_comparison_matches_books_and_uses_b5_minus_b1(tmp_path):
    dates = pd.bdate_range("2024-03-01", periods=7)
    panel = pd.MultiIndex.from_product([dates, range(46)], names=["date", "symbol"])
    panel = panel.to_frame(index=False).assign(
        open=10.0,
        close=10.0,
        adj_factor=1.0,
        lot_size=100,
        can_buy=True,
        can_sell=True,
        eligible=True,
    )
    panel.loc[(panel.date == dates[-1]) & (panel.symbol == 45), "close"] = 11
    scores = panel.loc[panel.date.isin([dates[0], dates[5]]), ["date", "symbol"]].copy()
    scores["score"] = -scores.symbol * 0.00001
    scores.loc[(scores.date == dates[5]) & (scores.symbol == 45), "score"] = 0.10
    panel["symbol"] = panel.symbol.astype(str)
    scores["symbol"] = scores.symbol.astype(str)
    index = pd.Series(100.0, index=dates)
    cfg = Config()
    books = {}
    for name, rank in [("B0", None), ("B1", 45)]:
        path = tmp_path / name
        path.mkdir()
        daily, orders = simulate(panel, scores, cfg, hold_rank=rank)
        daily.to_csv(path / "daily.csv", index=False)
        orders.to_csv(path / "orders.csv", index=False)
        books[name] = path
    result = scenario(
        panel,
        scores,
        cfg,
        index,
        volatility_ranks(index),
        tuple(quote_days(panel)),
        tmp_path / "case",
        books,
    )
    m = result["metrics"]
    assert m["B1"] == m["B4"]
    assert m["B5"]["net_return"] > m["B1"]["net_return"]
    assert m["B5"]["meets_targets"] is None
    assert result["decisions"]["switches_approved"] == 1
    curves = pd.read_csv(tmp_path / "case" / "curves.csv", index_col=0)
    gap = curves.B5.pct_change() - curves.B1.pct_change()
    assert result["increment"]["annualized_mean"] == pytest.approx(gap.mean() * 252)
