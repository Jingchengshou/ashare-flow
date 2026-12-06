"""Ex-post sector decomposition of unbuffered forecasts. Never used for fitting."""

from pathlib import Path

from .buffer_study import read_book
from .model import label_panel


def attribution(scores, frame, k):
    """Split each pick's excess into its sector mean and deviation from that mean."""
    keys = ["date", "symbol"]
    x = scores.merge(
        frame[[*keys, "industry", "target", "label_end"]], on=keys, how="left", validate="1:1"
    )
    mature = x.target.notna() & x.label_end.le(frame.date.max()) & x.industry.notna()
    x = x.loc[mature.groupby(x.date).transform("all")].copy()
    if x.empty or k < 1 or x.groupby("date").size().min() < k:
        raise ValueError("Insufficient mature candidates")
    x["sector"] = x.groupby(["date", "industry"]).target.transform("mean")
    x["within"] = x.target - x.sector
    top = (
        x.sort_values(["date", "score", "symbol"], ascending=[True, False, True])
        .groupby("date")
        .head(k)
    )
    weekly = top.groupby("date")[["sector", "within", "target"]].mean()
    counts = top.groupby(["date", "industry"]).size().groupby(level=0).max()
    distribution = top.industry.mask(top.industry.str.startswith("unclassified"), "unclassified")
    return {
        "weeks": len(weekly),
        "sector_bp": weekly.sector.mean() * 10_000,
        "within_bp": weekly.within.mean() * 10_000,
        "total_bp": weekly.target.mean() * 10_000,
        "weeks_at_least_half_one_sector": (counts * 2 >= k).sum(),
        "mean_largest_share": counts.mean() / k,
    }, distribution.value_counts().to_dict()


def summarize_window(panel, directory: Path, cfg):
    frame = label_panel(panel, cfg.horizon)
    rows, counts = [], []
    for file in sorted(directory.glob("*/*/scores.csv")):
        arm, variant = file.parts[-3:-1]
        key = {"window": directory.name, "arm": arm, "variant": variant}
        result, picks = attribution(read_book(file, scores=True), frame, cfg.top_k)
        rows.append({**key, **result})
        counts.extend({**key, "sector": s, "picks": n} for s, n in picks.items())
    return rows, counts
