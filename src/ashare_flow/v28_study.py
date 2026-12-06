"""Offline V2.8 entry point. Verify V2, attribute H10, replay four H5 phases and freeze."""

import argparse
import hashlib
import runpy
import subprocess
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import quote_days, simulate
from .buffer_study import read_book, verify_book
from .config import Config
from .features import BASE_FEATURES, FLOW_FEATURES, build_features
from .policies import historical_fees
from .v2_data import preflight
from .v2_models import common_schedule, label_panel_v2, walk_forward_v2
from .v2_replay import SCENARIOS, save_csv
from .v2_study import ROOT, digest, load_benchmark, panel_for, read_json, save_json

DESIGN = ROOT / "configs/v2-8.toml"
KEYS = ("holdout", "earlier", "course", "qlib", "benchmark")
V2_BASE = "b4c3a5c044af1ebd432742e5bbbdf2b342797bfb"
REAL_SCORE_SHA = {
    "B2-H5": "fed2dde04aacb66895a7a3ce42fd616d59b3220e1e0ed659c321390c0f228ca3",
    "B2-H10": "283e15554e8f0578821ff6a8ad9c51575bcf9df55a184946ca21427500075479",
    "B2-H5-252": "dda1a59b7f9342b588261eb266c6c408d2ee80f991e080585ff5ba1096865b36",
}
ARMS = {"B2-H5": (5, 126), "B2-H10": (10, 126), "B2-H5-252": (5, 252)}
CHECK_FIELDS = (
    "net_return",
    "max_drawdown",
    "annualized_return",
    "sharpe_zero_rf",
    "turnover",
    "mean_exposure",
    "fees_cny",
    "slippage_cny",
    "cost_cny",
    "first_halted",
)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_inputs(settings, data_root=None):
    base_config = tomllib.loads((ROOT / settings["v2_config"]).read_text(encoding="utf8"))
    paths = {key: ROOT / path for key, path in base_config["paths"].items()}
    if data_root is not None:
        paths = {key: data_root / path.name for key, path in paths.items()}
    info = preflight(paths["qlib"].parent, paths=paths)
    return base_config, paths, info


def inputs_fingerprint(info):
    return digest({key: info["inputs"][key]["digest"] for key in KEYS})


def setup_market(settings, data_root=None):
    base, paths, info = load_inputs(settings, data_root)
    missing = [key for key in KEYS if info["inputs"][key]["status"] != "READY"]
    if missing:
        raise FileNotFoundError("Missing or unverified pinned inputs: " + ", ".join(missing))
    public = read_json(ROOT / "docs/v2-summary.json")
    if any(info["inputs"][k]["digest"] != public["inputs"][k]["digest"] for k in KEYS):
        raise ValueError("The development inputs differ from the V2 published data scope")
    panel, audit = panel_for("continuous", {}, paths, info["inputs"])
    close = load_benchmark(paths["benchmark"])
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    if (
        dates[0] != pd.Timestamp(settings["raw_start"])
        or dates[-1] != pd.Timestamp(settings["data_end"])
        or close.reindex(dates).isna().any()
    ):
        raise ValueError("Unexpected development calendar or missing H00300 points")
    return base, paths, info, panel, audit, close, dates


def validate_scores(path, model):
    if file_hash(path) != REAL_SCORE_SHA[model]:
        raise ValueError(f"{model} scores do not match the frozen V2 SHA-256")
    scores = read_book(path, scores=True)
    if (
        scores.duplicated(["date", "symbol"]).any()
        or scores.trained_through.isna().any()
        or scores.trained_through.gt(scores.date).any()
        or not np.isfinite(scores.score).all()
    ):
        raise ValueError(f"Invalid frozen score dates or values for {model}")
    return scores


def prior_manifest(prior):
    public = read_json(ROOT / "docs/v2-summary.json")
    path = prior / "development.json"
    if not path.is_file():
        return None
    if file_hash(path) != public["freeze"]["development_result_sha256"]:
        raise ValueError("The V2 development archive failed its sealed manifest digest")
    original = read_json(path)
    for name, sha in REAL_SCORE_SHA.items():
        if original["windows"]["continuous"]["models"][name]["scores_sha256"] != sha:
            raise ValueError(f"The V2 published score fingerprint differs for {name}")
    return original


def reference_metrics(prior, name, scenario):
    if prior is not None:
        return prior["windows"]["continuous"]["models"][name]["metrics"][scenario]
    rows = read_json(ROOT / "docs/v2-summary.json")["comparisons"]
    return next(
        row
        for row in rows
        if (row["study"], row["window"], row["model"], row["scenario"])
        == ("V2", "continuous", name, scenario)
    )


def recover_scores(panel, dates, prior, out, fingerprint, resume):
    """Keep prior files read-only; regenerate only missing study scores at the frozen cadence."""
    recovered = out / "recovered-v2"
    original_manifest = prior_manifest(prior)
    copies = {}
    frame = None
    schedule = common_schedule(dates, train_days=252, horizons=(5, 10, 20))
    for name, (horizon, train_days) in ARMS.items():
        folder = prior / "development" / "continuous" / name
        if (folder / "scores.csv").is_file():
            table = validate_scores(folder / "scores.csv", name)
        else:
            folder = recovered / "development" / "continuous" / name
            if frame is None:
                frame = label_panel_v2(build_features(panel), dates, horizons=(5, 10))
            cfg = replace(Config(), horizon=horizon, train_days=train_days)
            table, refits = walk_forward_v2(
                frame,
                dates,
                cfg,
                True,
                schedule=schedule,
                checkpoints=folder / "checkpoints",
                fingerprint=fingerprint,
                resume=resume,
            )
            save_csv(table, folder / "scores.csv")
            table = validate_scores(folder / "scores.csv", name)
            save_json(folder / "refits.json", refits)
        if not pd.DatetimeIndex(table.date.unique()).equals(schedule.signals):
            raise ValueError(f"{name} score calendar differs from the frozen V2 phase")
        copies[name] = (table, folder)
    return copies, original_manifest


def simulated(panel, prepared, scores, scenario):
    cfg = replace(Config(), slippage_bps=SCENARIOS[scenario])
    return simulate(
        panel,
        scores,
        cfg,
        hold_rank=60,
        fee_schedule=historical_fees,
        prepared_days=prepared,
        execution_delay_sessions=int(scenario == "delay"),
    )


def compare_baseline(actual, expected, context):
    errors = {}
    for key in CHECK_FIELDS:
        left, right = actual[key], expected[key]
        equal = (
            left == right
            if (left is None or right is None or isinstance(right, str))
            else (np.isclose(left, right, atol=1e-12, rtol=1e-12))
        )
        if not equal:
            errors[key] = [left, right]
    if errors:
        raise ValueError(f"Unrounded V2 {context} reproduction failed: {errors}")


def verify_v2(panel, close, copies, original, out):
    from .v28_metrics import book_metrics

    result = {}
    anchor = copies["B2-H5"][0].date.min()
    bars = panel.loc[panel.date.ge(anchor)]
    prepared = tuple(quote_days(bars))
    for name, (scores, folder) in copies.items():
        items = {}
        for scenario in ("5", "10"):
            signal_books = folder / scenario
            target = out / "baseline" / name / scenario
            expected = reference_metrics(original, name, scenario)
            daily, orders = simulated(bars, prepared, scores, scenario)
            archived = all(
                (signal_books / filename).is_file() for filename in ("daily.csv", "orders.csv")
            )
            if archived:
                verify_book(signal_books, daily, orders)
            stats = book_metrics(daily, orders, bars, close)
            compare_baseline(stats, expected, f"{name}/{scenario}")
            save_csv(daily, target / "daily.csv")
            save_csv(orders, target / "orders.csv")
            items[scenario] = {
                "metrics": stats,
                "original_files_verified": archived,
                "original_files_sha256": (
                    {f: file_hash(signal_books / f) for f in ("daily.csv", "orders.csv")}
                    if archived
                    else None
                ),
            }
        result[name] = {"scores_sha256": REAL_SCORE_SHA[name], "scenarios": items}
    return result


def resolve_window(scores, lower, upper):
    lower, upper = pd.Timestamp(lower), pd.Timestamp(upper)
    selected = scores.loc[scores.date.between(lower, upper)]
    if selected.empty:
        raise ValueError("No shared weekly close inside requested trading window")
    return selected.reset_index(drop=True), selected.date.min(), upper


def costs_by_date(daily, orders, opens):
    """Actual cost recorded in the book, as a fraction of the previous own equity."""
    fills = orders.loc[orders.quantity.gt(0)].merge(opens, on=["date", "symbol"], validate="1:1")
    if fills.open.isna().any():
        raise ValueError("An execution lacks its unadjusted opening quote")
    spread = (
        ((fills.price - fills.open).abs() * fills.quantity + fills.fee).groupby(fills.date).sum()
    )
    equity = daily.set_index("date").equity
    return spread.reindex(equity.index, fill_value=0).div(equity.shift()).iloc[1:]


def book_detail(daily, orders, panel, close):
    from .v28_metrics import exposure_benchmark

    matched = exposure_benchmark(daily, close)["matched_return"].iloc[1:]
    costs = costs_by_date(daily, orders, panel[["date", "symbol", "open"]])
    net = daily.set_index("date").equity.pct_change(fill_method=None).iloc[1:]
    if not (net.index.equals(matched.index) and net.index.equals(costs.index)):
        raise ValueError("Execution costs and exposure refer to different dates")
    return pd.DataFrame({"net": net, "market": matched, "cost": costs})


def contribution(details):
    """Descriptive arithmetic decomposition of same-day returns using recorded costs."""
    phases = {}
    for phase, values in details.items():
        gap = values[252] - values[126]
        components = pd.DataFrame(
            {
                "net": gap.net,
                "lagged_market_exposure": gap.market,
                "direct_cost": -gap.cost,
                "remainder": gap.net - gap.market + gap.cost,
            }
        )
        phases[phase] = components
    if len(phases) != 4 or not all(f.index.equals(phases[0].index) for f in phases.values()):
        raise ValueError("Expected four identical daily indexes in decomposition")
    averaged = sum(phases.values()) / 4
    summaries = {
        "phase": {str(p): frame.mean().mul(252).to_dict() for p, frame in phases.items()},
        "joint": averaged.mean().mul(252).to_dict(),
    }
    error = averaged.net - averaged[["lagged_market_exposure", "direct_cost", "remainder"]].sum(
        axis=1
    )
    if error.abs().max() > 1e-12:
        raise ValueError("Daily return contribution does not reconcile")
    return averaged, summaries


def replay_window(name, range_, panel, prepared, scores_by_phase, manifest, labels, close, out):
    from .v28_metrics import book_metrics, daily_pair, exposure_benchmark, weekly_pair

    base_scores, start, end = resolve_window(
        scores_by_phase[0][126], max(range_[0], manifest["common_signal_start"]), range_[1]
    )
    bars = panel.loc[panel.date.between(start, end)]
    days = tuple((day, rows) for day, rows in prepared if start <= day <= end)
    metric = {phase: {scenario: {} for scenario in SCENARIOS} for phase in range(4)}
    filtered = {phase: {} for phase in range(4)}
    ledgers = {scenario: {phase: {} for phase in range(4)} for scenario in SCENARIOS}
    detail = {scenario: {phase: {} for phase in range(4)} for scenario in SCENARIOS}
    exposures = {}
    for phase in range(4):
        for train in (126, 252):
            table, _, _ = resolve_window(scores_by_phase[phase][train], start, end)
            if not table[["date", "symbol"]].equals(base_scores[["date", "symbol"]]):
                raise ValueError("Replays do not use the identical weekly candidate pool")
            filtered[phase][train] = table
            for scenario in SCENARIOS:
                print(name, phase, train, scenario, flush=True)
                daily, orders = simulated(bars, days, table, scenario)
                folder = out / name / f"p{phase}" / f"d{train}" / scenario
                save_csv(daily, folder / "daily.csv")
                save_csv(orders, folder / "orders.csv")
                ledgers[scenario][phase][train] = daily
                detail[scenario][phase][train] = book_detail(daily, orders, bars, close)
                metric[phase][scenario][train] = book_metrics(daily, orders, bars, close)
                if scenario == "10":
                    market = exposure_benchmark(daily, close)
                    label = f"p{phase}d{train}"
                    exposures[label] = daily.set_index("date").equity / Config().initial_cash
                    exposures[f"{label}_exposure_reference"] = market.matched_nav
                    exposures["H00300"] = market.market_nav
    save_csv(pd.DataFrame(exposures).rename_axis("date"), out / name / "equity.csv", index=True)
    report = {}
    for scenario, daily_sets in ledgers.items():
        daily, paired = daily_pair(daily_sets)
        matched, explanation = contribution(detail[scenario])
        save_csv(daily, out / name / f"daily-pair-{scenario}.csv", index=True)
        save_csv(matched, out / name / f"return-contributions-{scenario}.csv", index=True)
        report[scenario] = {**paired, "return_contributions_annualized": explanation}
    weekly, predicted = weekly_pair(filtered, labels, as_of=end)
    save_csv(weekly, out / name / "weekly-pair.csv", index=True)
    sizes = base_scores.groupby("date").size()
    return metric, {
        "start": start.date().isoformat(),
        "end": end.date().isoformat(),
        "sessions": len(days),
        "signals": len(sizes),
        "scored_rows_per_arm": int(sizes.sum()),
        "paired_daily": report,
        "paired_weekly": predicted,
    }


def source_manifest(path):
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True
    )
    files = sorted(Path(__file__).parent.glob("*.py"))
    return {
        "commit": git.stdout.strip(),
        "v2_reference_commit": V2_BASE,
        "config_sha256": file_hash(path),
        "protocol_sha256": file_hash(ROOT / "docs/v2-8-protocol.md"),
        "source_files_sha256": {p.name: file_hash(p) for p in files},
        "features": BASE_FEATURES + FLOW_FEATURES,
        "original_config": Config().__dict__,
    }


def verify_attribution_sources(out, copies, result, original, fingerprint):

    scores, folder = copies["B2-H10"]
    source = {
        "input_sha256": fingerprint,
        "scores_sha256": REAL_SCORE_SHA["B2-H10"],
        "risk_code_sha256": file_hash(Path(__file__).with_name("v28_risk.py")),
        "simulator_sha256": file_hash(Path(__file__).with_name("backtest.py")),
    }
    for code, bps in (("A", "5"), ("D", "10")):
        expected = reference_metrics(original, "B2-H10", bps)
        path = dict(result["paths"][code])
        path["first_halted"] = result["permanent_halt"][code]["trigger_date"]
        compare_baseline(path, expected, f"B2-H10/{code}")
        baseline_folder = folder / bps
        if all((baseline_folder / f).is_file() for f in ("daily.csv", "orders.csv")):
            target = out / "attribution" / code
            daily = read_book(target / "daily.csv")
            orders = read_book(target / "orders.csv")
            verify_book(baseline_folder, daily, orders)
    source["signals"] = int(scores.date.nunique())
    return source


def run_attribution(panel, close, copies, original, fingerprint, out, resume):
    from .v28_risk import run_risk_attribution

    folder = out / "attribution"
    existing = folder / "attribution.json"
    if resume and existing.is_file():
        risk = read_json(existing)
        source = verify_attribution_sources(out, copies, risk, original, fingerprint)
        prior = folder / "identity.json"
        if prior.is_file() and read_json(prior) != source:
            raise ValueError("The existing attribution has different inputs or source code")
    else:
        scores, archived = copies["B2-H10"]
        risk = run_risk_attribution(panel, scores, close, folder, archived=archived)
        source = verify_attribution_sources(out, copies, risk, original, fingerprint)
    save_json(folder / "identity.json", source)
    audit = folder / "execution-audit.json"
    if not (resume and audit.is_file()):
        score_dates = copies["B2-H10"][0].date.unique()
        audit_scenario = runpy.run_path(str(ROOT / "scripts/audit_v2_execution.py"))[
            "audit_scenario"
        ]
        result = {
            mode: audit_scenario(
                panel, folder / code, score_dates, mode, Config(), risk["paths"][code]
            )
            for code, mode in (("A", "5"), ("D", "10"))
        }
        save_json(audit, result)
    return risk


def forward_record(paths, bank_manifest, source, info, settings, out):
    """Freeze code and model cadence, then classify availability without evaluating later data."""
    freeze = {
        "source": source,
        "data_start": settings["raw_start"],
        "data_cutoff": settings["data_end"],
        "input_sha256": {k: info["inputs"][k]["digest"] for k in KEYS},
        "phase_manifest_sha256": file_hash(out / "phases/manifest.json"),
        "phase_manifest": bank_manifest,
        "observation_models": [126, 252],
    }
    path = out / "freeze.json"
    if path.exists() and read_json(path) != freeze:
        raise ValueError("Existing V2.8 freeze differs; preserve it and choose a new output")
    save_json(path, freeze)
    metadata = paths["qlib"].parent / "source-metadata"
    last_days = {}
    for kind in ("daily", "moneyflow"):
        tree = read_json(metadata / f"{kind}.json")["tree"]
        dates = [
            entry["path"].removesuffix(".csv")
            for entry in tree
            if entry["path"].endswith(".csv") and entry["path"].removesuffix(".csv").isdigit()
        ]
        last_days[kind] = pd.to_datetime(max(dates), format="%Y%m%d").date().isoformat()
    result = {
        "status": "BLOCKED",
        "status_text": "待同口径前向数据",
        "development": [settings["raw_start"], settings["data_end"]],
        "previously_seen_price_extension": ["2026-06-12", "2026-09-30"],
        "frozen_reference_files_last_available": last_days,
        "new_forward_records": 0,
        "historical_backfills_used": 0,
        "missing": ["冻结后生成的同口径资金流、行情、交易日历、时点成分和 H00300"],
    }
    save_json(out / "forward.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DESIGN)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--stage", choices=("verify", "attribution", "windows", "all", "report"), default="all"
    )
    args = parser.parse_args()
    settings = tomllib.loads(args.config.read_text(encoding="utf8"))
    if settings != tomllib.loads(DESIGN.read_text(encoding="utf8")):
        raise ValueError("V2.8 design differs from the preregistration")
    prior, out = args.prior or ROOT / settings["baseline"], args.out or ROOT / settings["out"]
    from .v28_report import report

    if args.stage == "report":
        report(out)
        return
    out.mkdir(parents=True, exist_ok=True)
    try:
        _, paths, info, panel, audit, close, dates = setup_market(settings, args.data_root)
    except FileNotFoundError as exc:
        save_json(out / "blocked.json", {"status": "BLOCKED", "reason": str(exc)})
        report(out)
        return
    fingerprint = inputs_fingerprint(info)
    save_json(out / "data-audit.json", {"input_fingerprint": fingerprint, "audit": audit, **info})
    copies, archived = recover_scores(panel, dates, prior, out, fingerprint, args.resume)
    if args.stage in ("verify", "all") or (
        args.stage == "windows" and not (out / "baseline.json").is_file()
    ):
        save_json(out / "baseline.json", verify_v2(panel, close, copies, archived, out))
    if args.stage in ("attribution", "all"):
        result = run_attribution(panel, close, copies, archived, fingerprint, out, args.resume)
        save_json(out / "attribution.json", result)
    if args.stage in ("windows", "all"):
        from .v28_metrics import training_gate
        from .v28_phase import build_phase_bank

        scores, manifest = build_phase_bank(
            panel, prior, out / "phases", input_digest=fingerprint, resume=args.resume
        )
        if any(
            manifest["phases"]["0"]["arms"][str(days)]["scores_sha256"] != REAL_SCORE_SHA[name]
            for name, days in (("B2-H5", 126), ("B2-H5-252", 252))
        ):
            raise ValueError("The phase-zero prediction does not match the verified V2 arm")
        labels = label_panel_v2(panel, dates, horizons=(5,))
        prepared = tuple(quote_days(panel))
        books, comparisons = {}, {}
        for name, range_ in settings["windows"].items():
            books[name], comparisons[name] = replay_window(
                name, range_, panel, prepared, scores, manifest, labels, close, out / "windows"
            )
            save_json(out / "window-partial.json", {"books": books, "comparisons": comparisons})
        gate = training_gate(books, comparisons["continuous"]["paired_daily"]["10"])
        save_json(out / "windows.json", {"books": books, "comparisons": comparisons, "gate": gate})
        forward_record(paths, manifest, source_manifest(args.config), info, settings, out)
    if args.stage == "all":
        report(out)


if __name__ == "__main__":
    main()
