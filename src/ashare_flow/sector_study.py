"""Matched industry ablations with an earlier, previously unused history."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .backtest import quote_days
from .config import Config
from .extension import extend_panel
from .factor_study import MODES, evaluate_forecasts
from .features import build_features
from .history import load_study
from .model import label_panel, walk_forward
from .ranking_metrics import weekly_ranking
from .regime_study import ARMS, load_scores
from .sector_attribution import summarize_window
from .sector_blocks import SECTORS, add_sectors

HOLDOUT = {"start": "2019-09-06", "end": "2020-12-31"}


def sector_metrics(scores, frame, k):
    """Measure concentration of unbuffered picks on the same mature signal dates."""
    weeks = weekly_ranking(scores, frame, k)
    ranked = scores.loc[scores.date.isin(weeks.index)].sort_values(
        ["date", "score", "symbol"], ascending=[True, False, True]
    )
    top = (
        ranked.groupby("date")
        .head(k)
        .merge(
            frame[["date", "symbol", "industry"]], on=["date", "symbol"], validate="1:1", how="left"
        )
    )
    if top.industry.isna().any():
        raise ValueError("Missing industry identifier")
    # Unknowns retain the history adapter's symbol-specific keys.
    shares = top.groupby(["date", "industry"]).size() / k
    weeks["max_sector_share"] = shares.groupby(level=0).max()
    weeks["sector_hhi"] = shares.pow(2).groupby(level=0).sum()
    weeks["unknown_share"] = top.industry.str.startswith("unclassified").groupby(top.date).mean()
    return weeks


def sector_forecasts(frame, cfg, with_flow, start):
    for name in ["S0", *SECTORS] if with_flow else ["S0", "S1"]:
        scores = walk_forward(frame, cfg, with_flow, block=name)
        scores = scores.loc[scores.date >= start].reset_index(drop=True)
        if scores.empty or scores.date.min() != start:
            raise ValueError("Missing scheduled first signal")
        yield name, scores


def run_window(panel, index, window, prior, baseline, previous, out):
    cfg = Config(**prior["config"])
    if cfg != Config():
        raise ValueError("Expected round-four settings")
    independent = window == "holdout"
    ref = HOLDOUT if independent else prior[window]["price"]
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    market = index.reindex(dates)
    start = pd.Timestamp(ref["start"])
    if not market.gt(0).all() or dates[-1] != pd.Timestamp(ref["end"]):
        raise ValueError("Invalid benchmark or history coverage")
    frame = label_panel(add_sectors(build_features(panel)), cfg.horizon)
    prepared = tuple(quote_days(panel.loc[panel.date >= start]))
    result = {
        "start": ref["start"],
        "end": ref["end"],
        "index_return": float(market.iloc[-1] / market.at[start] - 1),
        "arms": {},
    }
    for arm in ARMS:
        if window == "later" and arm == "price_flow":
            continue
        frozen = history = None
        if not independent:
            history = previous / window / arm
            source = baseline / arm if window == "original" else history
            frozen = load_scores(source / "scores.csv", prior[window][arm])
        stream = sector_forecasts(frame, cfg, arm == "price_flow", start)
        result["arms"][arm] = evaluate_forecasts(
            panel,
            frame,
            prepared,
            cfg,
            arm,
            window,
            out,
            stream,
            control_name="S0",
            metric_fn=sector_metrics,
            blocks=SECTORS,
            frozen=frozen,
            history=history,
        )
    return result


def screen(report):
    checks = {}
    for name in SECTORS:
        criteria = {}
        for window in ("earlier", "original", "holdout"):
            variants = report[window]["arms"]["price_flow"]["blocks"]
            new, ref = variants[name], variants["S0"]
            tests = {
                "top_excess": new["prediction"]["top_excess"] > ref["prediction"]["top_excess"]
            }
            for mode in MODES:
                tests[mode + "_net"] = new[mode]["net_return"] > ref[mode]["net_return"]
                tests[mode + "_risk"] = new[mode]["max_drawdown"] < 0.30
            criteria[window] = tests
        passed = all(all(criteria[w].values()) for w in ("earlier", "original"))
        confirmed = all(criteria["holdout"].values())
        checks[name] = {
            "criteria": criteria,
            "development": passed,
            "holdout": confirmed,
            "retain": passed and confirmed,
        }
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "earlier", "holdout", "qlib", "benchmark", "baseline", "previous", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        raise ValueError("Choose a new or empty output path")
    prior = json.loads((args.previous / "comparison.json").read_text(encoding="utf8"))
    index = pd.read_csv(args.benchmark, parse_dates=["date"]).set_index("date").close
    report = {
        "config": asdict(Config()),
        "features": SECTORS,
        "primary_pair": ["S0", "S4"],
        "audit": {},
    }
    attribution, distribution = [], []
    panel, audit = load_study(args.data, args.qlib)
    for window in ("original", "later", "earlier", "holdout"):
        if window == "later":
            panel, audit = extend_panel(panel, args.qlib)
        elif window == "earlier":
            panel, audit = load_study(args.earlier, args.qlib, start=20210104, end=20221230)
        elif window == "holdout":
            panel, audit = load_study(args.holdout, args.qlib, start=20190102, end=20201231)
            if audit["first"] != "2019-01-02" or audit["eligible_flow_coverage"] != 1:
                raise ValueError("Incomplete holdout history")
        if window != "holdout" and audit != prior["audit"][window]:
            raise ValueError(f"Input coverage changed for {window}")
        report["audit"][window] = audit
        report[window] = run_window(
            panel, index, window, prior, args.baseline, args.previous, args.out
        )
        rows, counts = summarize_window(panel, args.out / window, Config())
        attribution.extend(rows)
        distribution.extend(counts)
    pd.DataFrame(attribution).to_csv(
        args.out / "sector-attribution.csv", index=False, float_format="%.8f"
    )
    pd.DataFrame(distribution).sort_values(["window", "arm", "variant", "sector"]).to_csv(
        args.out / "sector-distribution.csv", index=False
    )
    report["screen"] = screen(report)
    (args.out / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
