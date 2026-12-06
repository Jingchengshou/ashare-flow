import json

import numpy as np
import pandas as pd
import pytest

from ashare_flow.diagnostics import compare_curves, pool_benchmark


def curves(n):
    return pd.DataFrame(
        1.0,
        index=pd.bdate_range("2023-12-27", periods=n),
        columns=["price", "price_flow", "pool_equal", "csi300"],
    )


def test_peak_precedes_trough_and_years_link_to_full_return():
    nav = curves(6)
    nav["price"] = [1, 1.2, 1.1, 0.9, 1.25, 1.4]
    report = compare_curves(nav)
    metrics = report["metrics"]["price"]
    assert metrics["peak"] == "2023-12-28"
    assert metrics["trough"] == "2024-01-01"
    assert metrics["max_drawdown"] == pytest.approx(0.25)
    assert metrics["annualized_return"] is None
    assert report["years"]["2023"]["price"] == pytest.approx(0.1)
    assert report["years"]["2024"]["price"] == pytest.approx(1.4 / 1.1 - 1)
    linked = np.prod([1 + y["price"] for y in report["years"].values()]) - 1
    assert linked == pytest.approx(metrics["net_return"])
    assert report["metrics"]["csi300"]["sharpe_zero_rf"] is None
    assert report["increment"]["ci_low"] is None
    json.dumps(report, allow_nan=False)


def test_paired_resampling_and_compounding_are_distinct():
    nav = curves(254)
    rng = np.random.default_rng(7)
    moves = rng.normal(0, 0.01, len(nav) - 1)
    nav["price"] = np.r_[1, np.cumprod(1 + moves)]
    nav["price_flow"] = np.r_[1, np.cumprod(1 + moves + 0.0002)]
    out = compare_curves(nav)
    assert out == compare_curves(nav)
    inc = out["increment"]
    assert inc["resamples"] == 3000 and inc["observations"] == 253
    for key in ("annualized_mean", "ci_low", "ci_high"):
        assert inc[key] == pytest.approx(252 * 0.0002)
    assert out["metrics"]["price"]["annualized_return"] == pytest.approx(
        nav.price.iloc[-1] ** (252 / 253) - 1
    )


def test_interval_matches_explicit_moving_block_resampling():
    nav = curves(48)
    spread = np.linspace(-0.004, 0.006, len(nav) - 1)
    nav["price_flow"] = np.r_[1, np.cumprod(1 + spread)]
    starts = np.random.default_rng(123).integers(0, len(spread) - 19, size=(3000, 3))
    sample = spread[starts[:, :, None] + np.arange(20)].reshape(3000, -1)[:, : len(spread)]
    low, high = np.quantile(252 * sample.mean(axis=1), [0.025, 0.975])
    inc = compare_curves(nav, seed=123)["increment"]
    assert (inc["ci_low"], inc["ci_high"]) == pytest.approx((low, high))


def test_single_date_and_bad_inputs():
    report = compare_curves(curves(1))
    assert report["increment"]["annualized_mean"] is None
    assert report["years"] == {}
    json.dumps(report, allow_nan=False)
    nav = curves(5)
    for bad in (nav.iloc[::-1], nav.assign(price=np.nan), nav * 0, pd.concat([nav, nav])):
        with pytest.raises(ValueError):
            compare_curves(bad)


def test_pool_enters_next_open_drifts_and_exits_after_overnight_move():
    dates = pd.bdate_range("2025-05-05", periods=5)
    bars = pd.DataFrame(
        [
            # Start with cash. The first overnight gap is not earned.
            (0, "A", 2, 2, 1),
            (0, "B", 5, 5, 1),
            (1, "A", 10, 20, 1),
            (1, "B", 10, 10, 1),
            # Equal capital at entry drifts to a 2:1 split, then 3:1.
            (2, "A", 20, 30, 1),
            (2, "B", 10, 10, 1),
            (2, "C", 2, 2, 1),
            # A splits 2:1. Adjusted A and B are worth 2 + 0.5 at the open.
            (3, "A", 20, 5, 2),
            (3, "B", 10, 5, 1),
            (3, "C", 4, 8, 1),
            (4, "C", 8, 6, 1),
        ],
        columns=["date", "symbol", "open", "close", "adj_factor"],
    )
    bars["date"] = dates[bars.date]
    bars["eligible"] = True
    bars.loc[(bars.date == dates[2]) & (bars.symbol == "B"), "eligible"] = False
    signals = bars.iloc[[0, 1, 5, 6]][["date", "symbol"]].assign(score=1.0)
    result = pool_benchmark(bars, signals)
    assert list(result.index) == list(dates)
    np.testing.assert_allclose(result, [1, 1.5, 2, 5, 3.75])
