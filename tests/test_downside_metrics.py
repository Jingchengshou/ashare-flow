import numpy as np
import pandas as pd
import pytest

from ashare_flow.downside_metrics import weekly_downside


def week(day, risk, targets):
    symbols = list("ABCDEFGHIJK")[: len(risk)]
    scores = pd.DataFrame(
        {"date": day, "symbol": symbols, "score": 0.0, "risk": risk, "trained_through": day}
    )
    labels = scores[["date", "symbol"]].assign(target=targets, label_end=day)
    return scores, labels


def test_uneven_buckets_ties_auc_and_proposed_entries():
    day = pd.Timestamp("2026-01-09")
    risk = [0.9, 0.8, 0.8, 0.8] + [0.3] * 7
    targets = [-0.3, -0.2, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4, 0.4, 0.4]
    scores, labels = week(day, risk, targets)
    result = weekly_downside(scores.iloc[::-1], labels, {day: list("BCJK")})
    assert result.index.tolist() == [day]
    row = result.iloc[0]
    # A and B form the bottom decile. B ties C and D in predicted risk.
    assert row.risk_auc == pytest.approx(17 / 18)
    assert row.brier == pytest.approx((0.1**2 + 0.2**2 + 2 * 0.8**2 + 7 * 0.3**2) / 11)
    assert row.brier_null == pytest.approx((2 * 0.9**2 + 9 * 0.1**2) / 11)
    assert row.high_risk_hit == pytest.approx(2 / 3)
    assert row.low_risk_hit == 0
    assert row.entries == 4
    assert row.bottom_rate == row.top_rate == 0.25
    assert row.mean_excess == pytest.approx(0.1)
    assert row.negative_excess == pytest.approx(-0.1)


def test_constant_risk_and_empty_list_keep_pool_estimates():
    day = pd.Timestamp("2026-01-09")
    scores, labels = week(day, [0.1] * 10, np.arange(9, -1, -1))
    row = weekly_downside(scores.iloc[::-1], labels, {day: []}).iloc[0]
    assert row.risk_auc == 0.5
    assert row.brier == row.brier_null == pytest.approx(0.09)
    assert row.high_risk_hit == 0
    assert row.low_risk_hit == 1 / 8
    assert row.entries == 0
    assert row[["bottom_rate", "top_rate", "mean_excess", "negative_excess"]].isna().all()


def test_per_week_groups_and_incomplete_dates():
    days = pd.bdate_range("2026-01-09", periods=4)
    batches = [week(d, [0.9, 0.8, 0.3, 0.1], [-0.1, 0, 0.2, 0.3]) for d in days]
    batches[1][0]["risk"] = [0.1, 0.2, 0.4, 0.5]
    batches[2][1].loc[2, "target"] = np.nan
    batches[3][1]["label_end"] = days[-1] + pd.Timedelta(days=1)
    scores, labels = [pd.concat(xs, ignore_index=True) for xs in zip(*batches, strict=True)]
    result = weekly_downside(scores, labels, {days[0]: ["A"], days[1]: list("BCD")})
    assert result.index.tolist() == days[:2].tolist()
    assert result.risk_auc.tolist() == [1, 0]
    assert result.entries.tolist() == [1, 3]
    assert result.bottom_rate.tolist() == [1, 0]
    assert result.negative_excess.tolist() == [-0.1, 0]
    with pytest.raises(ValueError, match="No complete"):
        weekly_downside(scores, labels.assign(target=np.nan), {})


def test_reject_invalid_probabilities_and_bad_selections():
    day = pd.Timestamp("2026-01-09")
    scores, labels = week(day, [0.9, 0.2, 0.1], [-0.1, 0, 0.1])
    for bad in [1.01, -0.01, np.nan]:
        with pytest.raises(ValueError, match="probabilities"):
            weekly_downside(scores.assign(risk=bad), labels, {})
    for bad in [["Z"], ["B", "B"]]:
        with pytest.raises(ValueError, match="Duplicate or unknown"):
            weekly_downside(scores, labels, {day: bad})
