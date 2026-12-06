"""Weekly forecast diagnostics for scores with arbitrary units."""

import numpy as np
import pandas as pd


def weekly_ranking(scores: pd.DataFrame, frame: pd.DataFrame, k: int, *, as_of=None) -> pd.DataFrame:
    """Evaluate fully observed signal dates before applying the portfolio buffer.

    Rank IC uses average ranks for ties. Top-k selection and realized relevance
    break ties by ascending symbol. Precision targets the realized top decile.
    """
    if type(k) is not int or k < 1:
        raise ValueError("Expected a positive integer k")
    sample = scores.merge(
        frame[["date", "symbol", "target", "label_end"]],
        on=["date", "symbol"],
        how="left",
        validate="1:1",
    )
    as_of = frame.date.max() if as_of is None else pd.Timestamp(as_of)
    weights = 1 / np.log2(np.arange(k) + 2)
    rows = []
    for day, group in sample.groupby("date"):
        if (
            group.label_end.isna().any()
            or group.label_end.max() > as_of
            or group.target.isna().any()
        ):
            continue
        n = len(group)
        if n < k or not np.isfinite(group[["score", "target"]]).all().all():
            raise ValueError("Expected at least k candidates with finite scores and returns")

        ranked = group.sort_values(["score", "symbol"], ascending=[False, True]).iloc[:k]
        actual = group.sort_values(["target", "symbol"], ascending=[False, True])
        # Grade boundaries round up, including when the universe is not divisible by ten.
        gains = pd.Series(0.0, index=actual.index)
        gains.iloc[: (n + 1) // 2] = 1
        gains.iloc[: (n + 4) // 5] = 3
        gains.iloc[: (n + 9) // 10] = 7
        selected = gains.loc[ranked.index]
        ic = np.nan
        if group.score.nunique() > 1 and group.target.nunique() > 1:
            ic = group.score.rank().corr(group.target.rank())
        rows.append(
            (
                day,
                ic,
                ranked.target.gt(0).mean(),
                ranked.target.mean(),
                selected.eq(7).mean(),
                (selected.to_numpy() @ weights) / (gains.iloc[:k].to_numpy() @ weights),
            )
        )

    if not rows:
        raise ValueError("No complete forecast weeks")
    return pd.DataFrame(
        rows,
        columns=["date", "rank_ic", "top_hit", "top_excess", "precision_at_k", "ndcg_at_k"],
    ).set_index("date")
