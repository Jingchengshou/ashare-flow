"""Weekly downside-probability diagnostics and outcomes for proposed new positions."""

import numpy as np
import pandas as pd


def weekly_downside(
    scores: pd.DataFrame, frame: pd.DataFrame, decisions: dict[pd.Timestamp, list[str]]
) -> pd.DataFrame:
    """Evaluate only complete signal weeks. Entry statistics exclude retained holdings.

    AUC uses average ranks for tied probabilities. Bucket boundaries use ascending
    symbol order to break ties, with each bucket size rounded up.
    """
    keys = ["date", "symbol"]
    sample = scores[[*keys, "risk"]].merge(
        frame[[*keys, "target", "label_end"]], on=keys, how="left", validate="1:1"
    )
    mature = (
        sample.label_end.notna() & sample.label_end.le(frame.date.max()) & sample.target.notna()
    )
    sample = sample.loc[mature.groupby(sample.date).transform("all")].sort_values(keys)
    if sample.empty:
        raise ValueError("No complete forecast weeks")
    if (
        sample.risk.isna().any()
        or not np.isfinite(sample[["risk", "target"]]).all().all()
        or not sample.risk.between(0, 1).all()
    ):
        raise ValueError("Expected finite returns and downside probabilities in [0, 1]")

    by_date = sample.groupby("date", sort=False)
    size = by_date.risk.transform("size")
    if size.min() < 2:
        raise ValueError("Downside metrics require at least two candidates per week")
    count = (size + 9) // 10
    bottom = by_date.target.rank(method="first") <= count
    top = by_date.target.rank(method="first", ascending=False) <= count
    high = by_date.risk.rank(method="first", ascending=False) <= (size + 4) // 5

    # The mean of this quantity over positives is the normalized Mann-Whitney U.
    auc = (by_date.risk.rank(method="average") - (count + 1) / 2) / (size - count)
    names = {pd.Timestamp(day): tickers for day, tickers in decisions.items()}
    choices = [(day, s) for day in sample.date.unique() for s in names.get(day, ())]
    entered = pd.MultiIndex.from_frame(sample[keys]).isin(choices)
    if entered.sum() != len(choices):
        raise ValueError("Duplicate or unknown entry in the scored universe")

    event = bottom.astype(float)
    values = pd.DataFrame(
        {
            "risk_auc": auc.where(bottom),
            "brier": (sample.risk - event) ** 2,
            "brier_null": (0.1 - event) ** 2,
            "high_risk_hit": event.where(high),
            "low_risk_hit": event.where(~high),
            "bottom_rate": event.where(entered),
            "top_rate": top.astype(float).where(entered),
            "mean_excess": sample.target.where(entered),
            "negative_excess": sample.target.clip(upper=0).where(entered),
        }
    )
    weeks = values.groupby(sample.date).mean()
    weeks.insert(5, "entries", values.mean_excess.groupby(sample.date).count())
    return weeks
