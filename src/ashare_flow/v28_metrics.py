"""Matched calendar diagnostics for the four V2.8 retraining phases."""

import numpy as np
import pandas as pd

from .buffer_study import execution_stats
from .diagnostics import block_interval
from .ranking_metrics import weekly_ranking
from .v2_replay import SCENARIOS, nav_metrics

PHASES = (0, 1, 2, 3)
TRAINING_DAYS = (126, 252)
DEVELOPMENT = ("holdout", "earlier", "course")
WEEKLY_METRICS = ("rank_ic", "top_excess")
SCORE_KEYS = ["date", "symbol"]


def _dates(values):
    dates = pd.DatetimeIndex(values)
    if (
        dates.empty
        or dates.hasnans
        or dates.tz is not None
        or not dates.is_monotonic_increasing
        or not dates.is_unique
        or not dates.equals(dates.normalize())
    ):
        raise ValueError("Expected ascending, unique exchange dates")
    return dates


def _indexed_daily(daily):
    result = daily.set_index("date")
    result.index = _dates(result.index).rename("date")
    if not np.isfinite(result.equity).all() or not result.equity.gt(0).all():
        raise ValueError("Expected positive, finite daily equity")
    return result


def exposure_benchmark(daily, close):
    """Positive H00300 close series and a zero-interest, prior-exposure reference."""
    ledger = _indexed_daily(daily)
    _dates(close.index)
    market = close.reindex(ledger.index)
    if not np.isfinite(market).all() or not market.gt(0).all():
        raise ValueError("H00300 close is incomplete on the ledger calendar")
    exposure = ledger.exposure
    if not np.isfinite(exposure).all() or not exposure.between(0, 1 + 1e-12).all():
        raise ValueError("Expected finite long-only portfolio exposure")
    market_return = market.pct_change(fill_method=None)
    matched_return = market_return * exposure.shift(1)
    return pd.DataFrame(
        {
            "market_return": market_return,
            "matched_return": matched_return,
            "market_nav": market / market.iloc[0],
            "matched_nav": (1 + matched_return.fillna(0)).cumprod(),
        }
    )


def book_metrics(daily, orders, panel, close):
    """Use V2 valuation conventions and summarize the complete risk and benchmark paths."""
    ledger = _indexed_daily(daily)
    if len(ledger) < 2 or ledger.halted.isna().any() or not ledger.cap.between(0, 1).all():
        raise ValueError("Expected at least one realized trading day and complete risk flags")
    reference = exposure_benchmark(daily, close)
    halted = ledger.index[ledger.halted.astype(bool)]
    risk_days = {format(cap, "g"): int(days) for cap, days in ledger.cap.value_counts().items()}
    return {
        **nav_metrics(ledger.equity),
        **execution_stats(daily, orders, panel),
        "first_halted": halted[0].date().isoformat() if len(halted) else None,
        "risk_days": dict(sorted(risk_days.items())),
        "benchmark": nav_metrics(reference.market_nav),
        "exposure_matched": nav_metrics(reference.matched_nav),
    }


def paired_blocks(series, blocks, *, scale=1):
    """Bootstrap one already-paired date series with the registered seed and repetitions."""
    _dates(series.index)
    values = series.to_numpy(dtype=float)
    observed = np.isfinite(values)
    return {
        "mean": float(values[observed].mean() * scale) if observed.any() else None,
        "observations": int(observed.sum()),
        "scheduled_observations": len(values),
        "blocks": {
            str(size): {
                "repeats": 3000,
                "ci_95": block_interval(values, 42, block=size, scale=scale).tolist(),
            }
            if observed.all() and len(values) >= 2 * size
            else None
            for size in blocks
        },
    }


def _check_arms(arms):
    if set(arms) != set(PHASES) or any(set(pair) != set(TRAINING_DAYS) for pair in arms.values()):
        raise ValueError("Expected both training windows in all four registered phases")


def daily_pair(ledgers):
    """First average the four long-minus-short changes on each common return date."""
    _check_arms(ledgers)
    terms, phase_report = {}, {}
    dates = None
    for phase in PHASES:
        equities = [_indexed_daily(ledgers[phase][days]).equity for days in TRAINING_DAYS]
        for equity in equities:
            if dates is None:
                dates = equity.index
            if not equity.index.equals(dates) or len(dates) < 2:
                raise ValueError("All eight ledgers must share an identical trading calendar")
        returns = [equity.pct_change(fill_method=None).iloc[1:] for equity in equities]
        terms.update(
            {f"p{phase}_{days}": ret for days, ret in zip(TRAINING_DAYS, returns, strict=True)}
        )
        terms[f"p{phase}_delta"] = returns[1] - returns[0]
        annualized = [nav_metrics(equity)["annualized_return"] for equity in equities]
        yearly = [(1 + ret).groupby(ret.index.year).prod() - 1 for ret in returns]
        phase_report[str(phase)] = {
            "annualized_126": annualized[0],
            "annualized_252": annualized[1],
            "annualized_difference": annualized[1] - annualized[0]
            if all(value is not None for value in annualized)
            else None,
            "yearly_net_126": {str(year): float(ret) for year, ret in yearly[0].items()},
            "yearly_net_252": {str(year): float(ret) for year, ret in yearly[1].items()},
            "yearly_net_difference": {
                str(year): float(ret) for year, ret in (yearly[1] - yearly[0]).items()
            },
        }
    result = pd.DataFrame(terms)
    result["joint_delta"] = result[[f"p{phase}_delta" for phase in PHASES]].mean(axis=1)
    report = {
        **paired_blocks(result.joint_delta, (20, 40)),
        "annualized": paired_blocks(result.joint_delta, (20, 40), scale=252),
        "phase_metrics": phase_report,
        "first_signal": dates[0].date().isoformat(),
        "last_close": dates[-1].date().isoformat(),
    }
    return result, report


def weekly_pair(scores_by_phase, labels, *, as_of, k=30):
    """Measure both H5 models on every shared, realized weekly candidate cross-section."""
    _check_arms(scores_by_phase)
    if "target_h5" in labels:
        labels = labels[SCORE_KEYS + ["target_h5", "label_end_h5"]].rename(
            columns={"target_h5": "target", "label_end_h5": "label_end"}
        )
    if labels.duplicated(SCORE_KEYS).any():
        raise ValueError("Expected unique date and symbol label rows")
    cutoff = pd.Timestamp(as_of)
    common = None
    scores = {}
    for phase in PHASES:
        for days in TRAINING_DAYS:
            table = scores_by_phase[phase][days]
            if (
                table.empty
                or table[SCORE_KEYS].isna().any().any()
                or table.duplicated(SCORE_KEYS).any()
                or not np.isfinite(table.score).all()
                or table.date.max() > cutoff
            ):
                raise ValueError("Expected unique, finite and as-of weekly forecasts")
            if "trained_through" in table and (
                table.trained_through.isna().any() or table.trained_through.gt(table.date).any()
            ):
                raise ValueError("Weekly forecast uses an immature training target")
            table = table.set_index(SCORE_KEYS).sort_index()
            if common is None:
                common = table.index
            if not table.index.equals(common):
                raise ValueError("All eight weekly forecasts must share the same date-symbol pool")
            scores[phase, days] = table.reset_index()
    realized = labels.set_index(SCORE_KEYS).reindex(common)
    row_known = np.isfinite(realized.target) & realized.label_end.le(cutoff)
    known = row_known.groupby(level="date").all()
    mature = known.index[known]
    if mature.empty:
        raise ValueError("No common week has fully realized five-day targets")
    timeline = _dates(known.loc[mature[0] : mature[-1]].index).rename("date")
    labels = realized.reset_index()
    terms = {}
    for (phase, days), table in scores.items():
        evaluated = weekly_ranking(table.loc[table.date.isin(mature)], labels, k, as_of=cutoff)
        terms.update(
            {
                f"p{phase}_{days}_{name}": evaluated[name].reindex(timeline)
                for name in WEEKLY_METRICS
            }
        )
    result = pd.DataFrame(terms)
    report = {
        "signal_weeks": len(known),
        "complete_weeks": int(known.sum()),
        "phase_metrics": {},
    }
    for phase in PHASES:
        phase_stats = {}
        for name in WEEKLY_METRICS:
            short = result[f"p{phase}_126_{name}"]
            long = result[f"p{phase}_252_{name}"]
            result[f"p{phase}_{name}_delta"] = long - short
            paired = short.notna() & long.notna()
            phase_stats[name] = {
                "mean_126": float(short.loc[paired].mean()) if paired.any() else None,
                "mean_252": float(long.loc[paired].mean()) if paired.any() else None,
                **paired_blocks(result[f"p{phase}_{name}_delta"], (4, 8)),
            }
        report["phase_metrics"][str(phase)] = phase_stats
    for name in WEEKLY_METRICS:
        gap = result[[f"p{phase}_{name}_delta" for phase in PHASES]].mean(axis=1, skipna=False)
        result[f"{name}_delta"] = gap
        complete = gap.notna()
        report[name] = {
            f"mean_{days}": float(
                result.loc[complete, [f"p{phase}_{days}_{name}" for phase in PHASES]]
                .to_numpy()
                .mean()
            )
            if complete.any()
            else None
            for days in TRAINING_DAYS
        }
        report[name].update(paired_blocks(gap, (4, 8)))
    return result, report


def training_gate(results, primary):
    """Apply the predeclared decision to all replay cells and the joint daily interval."""
    try:
        return_differences = {
            name: {
                scenario: {
                    str(phase): results[name][phase][scenario][252]["net_return"]
                    - results[name][phase][scenario][126]["net_return"]
                    for phase in PHASES
                }
                for scenario in SCENARIOS
            }
            for name in ("continuous", *DEVELOPMENT)
        }
        drawdowns = {
            name: {
                scenario: {
                    str(phase): float(results[name][phase][scenario][252]["max_drawdown"])
                    for phase in PHASES
                }
                for scenario in SCENARIOS
            }
            for name in ("continuous", *DEVELOPMENT)
        }
        interval = primary["blocks"]["20"]
        bounds = None if interval is None else interval["ci_95"]
        for cube in (return_differences, drawdowns):
            if not all(
                np.isfinite(value)
                for scenarios in cube.values()
                for phases in scenarios.values()
                for value in phases.values()
            ):
                raise ValueError("nonfinite registered replay value")
        if bounds is not None and (
            len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]
        ):
            raise ValueError("invalid primary interval")
    except (KeyError, TypeError, ValueError):
        return {"status": "INCOMPLETE", "verdict": "必要配对结果缺失", "priority_forward": False}

    positive = {
        scenario: sum(change > 0 for change in return_differences["continuous"][scenario].values())
        for scenario in ("5", "10")
    }
    medians = {
        name: float(np.median(list(return_differences[name]["10"].values())))
        for name in DEVELOPMENT
    }
    breaches = [
        {"window": name, "scenario": scenario, "phase": int(phase), "max_drawdown": value}
        for name, scenarios in drawdowns.items()
        for scenario, phases in scenarios.items()
        for phase, value in phases.items()
        if value >= 0.30
    ]
    checks = {
        "continuous_5bp_at_least_three": bool(positive["5"] >= 3),
        "continuous_10bp_at_least_three": bool(positive["10"] >= 3),
        "at_least_two_positive_development_medians": sum(value > 0 for value in medians.values())
        >= 2,
        "earlier_median_nonnegative": medians["earlier"] >= 0,
        "all_long_window_drawdowns_below_30pct": not breaches,
    }
    point_gate_pass = all(checks.values())
    contains_zero = bounds is not None and bounds[0] <= 0 <= bounds[1]
    priority = bool(point_gate_pass and bounds is not None and bounds[0] > 0)
    verdict = "未通过继续研究门槛"
    if priority:
        verdict = "优先前向观察"
    elif contains_zero or bounds is None:
        verdict = "证据不足"
    return {
        "status": "PASS" if bounds is not None else "INCOMPLETE",
        "checks": checks,
        "continuous_positive_phases": {key: int(n) for key, n in positive.items()},
        "development_10bp_median_net_differences": medians,
        "return_differences": return_differences,
        "drawdown_breaches": breaches,
        "point_gate_pass": point_gate_pass,
        "primary_ci_95": bounds,
        "primary_contains_zero": contains_zero if bounds is not None else None,
        "priority_forward": priority,
        "verdict": verdict,
    }
