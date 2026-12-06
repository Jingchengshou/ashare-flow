import numpy as np
import pandas as pd
import pytest

from ashare_flow.ranking_metrics import weekly_ranking


def make_week(scores, targets):
    day = pd.Timestamp("2025-04-04")
    symbols = list("ABCDEFGHIJK")[: len(scores)]
    predictions = pd.DataFrame({"date": day, "symbol": symbols, "score": scores})
    labels = predictions[["date", "symbol"]].assign(target=targets, label_end=day)
    return predictions, labels


def test_uneven_universe_and_discounted_order():
    # Among 11 stocks the top bands contain 2, 1, 3 stocks, respectively.
    scores, labels = make_week([3, 0, 2, 4, 0, 0, 5, 0, 0, 0, 0], np.arange(5, -6, -1))
    row = weekly_ranking(scores, labels, 4).iloc[0]
    weights = 1 / np.log2([2, 3, 4, 5])
    assert row.precision_at_k == 0.25
    assert row.top_hit == 0.75
    assert row.top_excess == 2.25
    assert row.ndcg_at_k == pytest.approx(([0, 1, 7, 3] @ weights) / ([7, 7, 3, 1] @ weights))


def test_symbol_tiebreaks_apply_to_realized_and_predicted_order():
    scores, labels = make_week([1, 1, -1, 2], [0.2, 0.2, -0.1, -0.3])
    row = weekly_ranking(scores.iloc[::-1], labels.iloc[::-1], 2).iloc[0]
    assert row.top_hit == 0.5
    assert row.top_excess == pytest.approx(-0.05)
    assert row.precision_at_k == 0.5
    assert row.ndcg_at_k == pytest.approx((7 / np.log2(3)) / (7 + 1 / np.log2(3)))
    assert row.rank_ic == pytest.approx(scores.score.rank().corr(labels.target.rank()))


def test_flat_scores_keep_head_metrics_without_fabricating_rank_ic():
    scores, labels = make_week([1, 1, 1], [0.1, 0, -0.1])
    row = weekly_ranking(scores.iloc[::-1], labels, 2).iloc[0]
    assert np.isnan(row.rank_ic)
    assert row.top_hit == row.precision_at_k == 0.5
    assert row.ndcg_at_k == 1


def test_partial_or_unmatured_week_is_never_scored():
    scores, labels = make_week([0.3, 0.1, 0.2], [0.1, 0, -0.1])
    day = scores.date.iloc[0]
    after = day + pd.Timedelta(days=7)
    both = pd.concat([scores, scores.assign(date=after)], ignore_index=True)
    incomplete = labels.assign(date=after, label_end=after)
    incomplete.loc[0, "target"] = np.nan
    frame = pd.concat([labels, incomplete], ignore_index=True)
    assert weekly_ranking(both, frame, 2).index.tolist() == [day]
    with pytest.raises(ValueError, match="No complete"):
        weekly_ranking(both, frame.assign(label_end=after + pd.Timedelta(days=1)), 2)
    with pytest.raises(ValueError, match="at least k"):
        weekly_ranking(scores, labels, 4)
