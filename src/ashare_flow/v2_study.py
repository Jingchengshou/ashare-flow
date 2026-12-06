"""Reproducible, offline V2 research stages and out-of-sample freeze gate."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tomllib
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .backtest import quote_days
from .buffer_study import verify_book
from .config import Config
from .diagnostics import _metrics
from .extension import extend_panel
from .features import build_features
from .history import load_study
from .model import label_panel, walk_forward
from .v2_data import preflight
from .v2_replay import ensure_same_reference, nav_metrics, replay, save_csv

ROOT = Path(__file__).resolve().parents[2]
FULL = ("holdout", "earlier", "course")
REFERENCE = {"course": "original", "holdout": "holdout", "earlier": "earlier", "later": "later"}
BASELINE = "B2-H5"
CANDIDATES = (
    "B2-H10",
    "B2-H20",
    "B2-XGB-H5",
    "B2-XGB-H10",
    "B2-CAT-H5",
    "B2-CAT-H10",
    "B2-EXPERT-H10",
    "B2-FUSION",
)
DEPENDENCIES = ("numpy", "pandas", "scipy", "lightgbm", "scikit-learn", "xgboost", "catboost")


def digest(content):
    material = (
        content
        if isinstance(content, bytes)
        else json.dumps(content, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf8")
    )
    return hashlib.sha256(material).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent, delete=False) as file:
        file.write(body)
        temporary = Path(file.name)
    temporary.replace(path)


def environment():
    versions = {}
    for package in DEPENDENCIES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "libraries": versions,
        "threads_per_estimator": 1,
    }


def provenance(config):
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, encoding="utf8", check=True
    ).stdout.strip()
    files = sorted(Path(__file__).parent.glob("*.py"))
    return {
        "commit": revision,
        "code_sha256": digest({file.name: digest(file.read_bytes()) for file in files}),
        "protocol_sha256": digest((ROOT / "docs/v2-protocol.md").read_bytes()),
        "config_sha256": digest(config.read_bytes()),
        "environment": environment(),
    }


def identity(source):
    return {key: value for key, value in source.items() if key != "commit"}


def load_benchmark(path):
    frame = pd.read_csv(path, parse_dates=["date"])
    if list(frame.columns) != ["date", "close"]:
        raise ValueError("H00300 benchmark needs date,close columns")
    index = frame.set_index("date", verify_integrity=True).close
    if (
        not index.index.is_monotonic_increasing
        or not np.isfinite(index).all()
        or not index.gt(0).all()
    ):
        raise ValueError("Invalid H00300 close series")
    return index


def audit_benchmark(index, dates):
    covered = index.reindex(dates)
    if covered.isna().any():
        return {"status": "BLOCKED", "missing_sessions": int(covered.isna().sum())}, None
    equity = covered / covered.iloc[0]
    return {"status": "PASS", **nav_metrics(equity)}, equity


def describe_run(config_path, paths, out, *, include_reserve=False):
    check = preflight(paths["qlib"].parent, paths=paths, include_reserve=include_reserve)
    check["source"] = provenance(config_path)
    save_json(out / ("reserve-preflight.json" if include_reserve else "preflight.json"), check)
    return check


def status(state, **details):
    return {"status": state, **details}


def prerequisite(inputs, *keys):
    return [key for key in keys if inputs.get(key, {}).get("status") != "READY"]


def panel_for(name, windows, paths, inputs):
    if name == "continuous":
        missing = prerequisite(inputs, *FULL, "qlib")
        if missing:
            raise FileNotFoundError("Missing or unverified " + ", ".join(missing))
        return load_study(
            paths["holdout"],
            paths["qlib"],
            start=20190102,
            end=20260612,
            additional_roots=(paths["earlier"], paths["course"]),
        )
    key = "course" if name == "later" else name
    missing = prerequisite(inputs, key, "qlib")
    if missing:
        raise FileNotFoundError("Missing or unverified " + ", ".join(missing))
    setup = windows[key]
    start, end = (int(setup[k].replace("-", "")) for k in ("preheat", "end"))
    panel, audit = load_study(paths[key], paths["qlib"], start=start, end=end)
    if name == "later":
        return extend_panel(panel, paths["qlib"])
    if audit["first"] != setup["preheat"] or audit["last"] != setup["end"]:
        raise ValueError("Incomplete initial-to-final calendar")
    return panel, audit


def evaluations(
    panel, scores, cfg, arm, index, folder, *, scenarios=("5", "10"), reconstruct=False
):
    from .v2_evaluation import reconstruct_ledger

    panel = panel.loc[panel.date.ge(scores.date.min())]
    prepared = tuple(quote_days(panel))
    dates = pd.DatetimeIndex([d for d, _ in prepared])
    stats, equity_tables = {}, {}
    for scenario in scenarios:
        result, equity, daily, orders = replay(
            panel,
            scores,
            cfg,
            arm,
            scenario,
            folder / scenario,
            prepared=prepared,
        )
        if reconstruct and scenario == "5":
            rebuilt, positions = reconstruct_ledger(panel, daily, orders, cfg.initial_cash)
            save_csv(rebuilt, folder / scenario / "independent-ledger.csv")
            save_csv(positions, folder / scenario / "closing-positions.csv")
            result["independent_reconstruction"] = "PASS"
        stats[scenario] = result
        equity_tables[scenario] = equity
    benchmark, benchmark_equity = audit_benchmark(index, dates)
    chart_data = pd.DataFrame(equity_tables) / cfg.initial_cash
    if benchmark_equity is not None:
        chart_data["H00300"] = benchmark_equity
    save_csv(chart_data.rename_axis("date"), folder / "equity.csv", index=True)
    return stats, equity_tables, benchmark


def legacy_window(panel, name, window, cfg, index, out, archive=None):
    """Train on the original V1 phase; compare score bytes and published unrounded results."""
    original = REFERENCE[name]
    sector = read_json(ROOT / "docs/sector-study.json")[original]
    portfolio = read_json(ROOT / "docs/portfolio-study.json")[original]
    frame = label_panel(build_features(panel), cfg.horizon)
    start = pd.Timestamp(window["start"])
    results = {}
    for arm in sector["arms"]:
        scores = walk_forward(frame, cfg, with_flow=(arm == "price_flow"), block="S0")
        scores = scores.loc[scores.date.ge(start)].reset_index(drop=True)
        variant = "B2" if arm == "price_flow" else "B1"
        dest = out / variant
        save_csv(scores, dest / "scores.csv")
        current = (dest / "scores.csv").read_bytes()
        actual = {"LF": digest(current), "CRLF": digest(current.replace(b"\n", b"\r\n"))}
        ref = portfolio["arms"][arm]
        expected = sector["arms"][arm]["blocks"]["S0"]["score_sha256"]
        matching = ref["score_sha256"] == expected and expected in actual.values()
        stats, navs, benchmark = evaluations(
            panel,
            scores,
            cfg,
            variant,
            index,
            dest,
            reconstruct=(name == "course" and variant == "B2"),
        )
        discrepancy, articles = {}, {}
        for bps, mode in (("5", "base"), ("10", "double_slippage")):
            requested = ref[mode]["rules"]["C0"]
            historical = _metrics(navs[bps], navs[bps].pct_change(fill_method=None).iloc[1:])
            different = ensure_same_reference({**stats[bps], **historical}, requested)
            if different:
                discrepancy[bps] = different
            source = archive / original / arm / "S0" / mode if archive is not None else None
            if source is not None and all(
                (source / f"{f}.csv").is_file() for f in ("daily", "orders")
            ):
                daily, orders = [
                    pd.read_csv(
                        dest / bps / f"{f}.csv", parse_dates=["date"], float_precision="round_trip"
                    )
                    for f in ("daily", "orders")
                ]
                try:
                    verify_book(source, daily, orders)
                    articles[bps] = "PASS"
                except ValueError:
                    articles[bps] = "FAILED"
            else:
                articles[bps] = "UNAVAILABLE"
        results[variant] = status(
            "PASS"
            if matching and not discrepancy and "FAILED" not in articles.values()
            else "FAILED",
            summary_discrepancies=discrepancy,
            scores_sha256=actual,
            expected=expected,
            individually_archived_ledgers=articles,
            metrics=stats,
            benchmark=benchmark,
        )
    return results


def build_variant_specs(cfg, *, reserve_candidate=None, reserve=False, allow_experts=False):
    def spec(name, horizon, algorithm="lightgbm", days=None, cutoff=None, expert=False):
        return (
            name,
            replace(cfg, horizon=horizon, train_days=days or cfg.train_days),
            algorithm,
            cutoff,
            expert,
        )

    base = [spec(BASELINE, 5), spec("B2-H10", 10)]
    if reserve and reserve_candidate in (None, "B2-H10"):
        return base
    variants = base + [
        spec("B2-H20", 20),
        spec("B1-H5", 5),
        spec("B1-H10", 10),
        spec("B2-H5-252", 5, days=252),
        *(spec(f"B2-H{h}-CUTOFF", h, cutoff=20) for h in (5, 10, 20)),
        *(
            spec(f"B2-{short}-H{h}", h, alg)
            for short, alg in (("XGB", "xgboost"), ("CAT", "catboost"))
            for h in (5, 10)
        ),
    ]
    if allow_experts:
        variants.append(spec("B2-EXPERT-H10", 10, expert=True))
    if reserve:
        names = {BASELINE, reserve_candidate}
        if reserve_candidate == "B2-FUSION":
            names.add("B2-H10")
        variants = [variant for variant in variants if variant[0] in names]
    return variants


def known_state(panel, index):
    from .v2_evaluation import market_regime

    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    if index.reindex(dates).isna().any():
        return None
    return market_regime(index.reindex(dates), panel)


def model_window(
    panel,
    name,
    windows,
    cfg,
    index,
    dest,
    key,
    resume,
    *,
    available,
    regime=None,
    expert=False,
    reserve_candidate=None,
):
    from .v2_evaluation import paired_return_report, prediction_report, trade_regime_report
    from .v2_models import common_schedule, fuse_horizons, label_panel_v2, walk_forward_v2

    dest.mkdir(parents=True, exist_ok=True)
    frame = label_panel_v2(
        build_features(panel), pd.DatetimeIndex(panel.date.unique()).sort_values()
    )
    dates = pd.DatetimeIndex(panel.date.unique()).sort_values()
    start = windows.get(name, {}).get("start")
    schedule = common_schedule(
        dates,
        train_days=252 if name == "continuous" else 126,
        horizons=(5, 10, 20),
        start=start,
    )
    active_regime = None if regime is None else regime["state"]
    specs = build_variant_specs(
        cfg,
        reserve=name == "reserve",
        reserve_candidate=reserve_candidate,
        allow_experts=expert,
    )
    if name != "continuous":
        specs = [s for s in specs if s[0] != "B2-H5-252"]
    results, forecasts, books = {}, {}, {}
    for model, settings, algorithm, cutoff, use_expert in specs:
        if algorithm != "lightgbm" and available.get(algorithm) is None:
            results[model] = status("SKIPPED", reason=f"{algorithm} is unavailable")
            continue
        if use_expert and active_regime is None:
            results[model] = status("BLOCKED", reason="H00300 history is missing")
            continue
        print(name, model, "training", flush=True)
        try:
            forecast, refits = walk_forward_v2(
                frame,
                dates,
                settings,
                model.startswith("B2"),
                schedule=schedule,
                algorithm=algorithm,
                common_training_horizon=cutoff,
                states=active_regime if use_expert else None,
                checkpoints=dest / model / "checkpoints",
                fingerprint=key,
                resume=resume,
            )
        except (ValueError, ImportError) as exc:
            results[model] = status("FAILED", error=str(exc))
            continue
        forecasts[model] = forecast
        save_json(dest / model / "refits.json", refits)
    if (name != "reserve" or reserve_candidate == "B2-FUSION") and {BASELINE, "B2-H10"}.issubset(
        forecasts
    ):
        forecasts["B2-FUSION"] = fuse_horizons(forecasts[BASELINE], forecasts["B2-H10"])

    for model, scores in forecasts.items():
        print(name, model, "replay", flush=True)
        folder = dest / model
        save_csv(scores, folder / "scores.csv")
        scenarios = (
            ("5", "10", "20", "delay")
            if name == "reserve" or model in {BASELINE, "B2-H10"}
            else ("5", "10")
        )
        try:
            metrics, equity, benchmark = evaluations(
                panel,
                scores,
                cfg,
                model[:2],
                index,
                folder,
                scenarios=scenarios,
                reconstruct=name == "reserve" and model == BASELINE,
            )
        except (ValueError, ArithmeticError) as exc:
            results[model] = status("FAILED", error=str(exc))
            continue
        books[model] = equity
        results[model] = status(
            "PASS",
            scores_sha256=digest((folder / "scores.csv").read_bytes()),
            signal_weeks=int(scores.date.nunique()),
            benchmark=benchmark,
            metrics=metrics,
        )
        if active_regime is not None:
            daily, orders = [
                pd.read_csv(folder / "5" / f"{f}.csv", parse_dates=["date"])
                for f in ("daily", "orders")
            ]
            results[model]["regime_trading"] = trade_regime_report(daily, orders, active_regime)
    for model, equity in books.items():
        control = BASELINE if name == "reserve" else comparison_reference(model)
        if control in books and control != model:
            results[model]["paired_returns"] = {
                scenario: paired_return_report(
                    books[control][scenario],
                    nav,
                    seed=cfg.seed,
                    family_size=1 if model == "B2-H10" else len(CANDIDATES) - 1,
                )
                for scenario, nav in equity.items()
            }
        if model == "B2-FUSION" and "B2-H10" in books:
            results[model]["paired_returns_vs_H10"] = {
                scenario: paired_return_report(
                    books["B2-H10"][scenario],
                    nav,
                    seed=cfg.seed,
                    family_size=len(CANDIDATES) - 1,
                )
                for scenario, nav in equity.items()
            }

    prediction = status("NOT_RUN", reason="No matched scores")
    if BASELINE in forecasts:
        weekly, summary = prediction_report(
            forecasts,
            frame,
            k=cfg.top_k,
            seed=cfg.seed,
            as_of=dates[-1],
            states=active_regime,
            reference=BASELINE,
            family_sizes={name: len(CANDIDATES) - 1 for name in CANDIDATES if name != "B2-H10"},
        )
        for control in ("B1-H5", "B2-H5-CUTOFF", "B2-H10"):
            matches = {
                name: forecast
                for name, forecast in forecasts.items()
                if comparison_reference(name) == control
                or name == control
                or (control == "B2-H10" and name == "B2-FUSION")
            }
            if control in matches and len(matches) > 1:
                _, matched_summary = prediction_report(
                    matches,
                    frame,
                    k=cfg.top_k,
                    seed=cfg.seed,
                    as_of=dates[-1],
                    reference=control,
                    family_sizes={name: len(CANDIDATES) - 1 for name in matches},
                )
                summary.setdefault("within_family_paired", {})[control] = matched_summary["paired"]
        save_csv(weekly, dest / "prediction-weeks.csv")
        prediction = status("PASS", summary=summary)
        if forecasts[BASELINE].date.nunique() == 0:
            raise ValueError("No common prediction calendar")
    return {
        "models": results,
        "predictions": prediction,
        "first_signal": str(schedule.signals[0].date()),
    }


def comparison_reference(model):
    if model.startswith("B1"):
        return "B1-H5"
    if model.endswith("-CUTOFF"):
        return "B2-H5-CUTOFF"
    if model.endswith("-H10") and any(part in model for part in ("-XGB-", "-CAT-", "-EXPERT-")):
        return "B2-H10"
    return BASELINE


def maybe_run(operation):
    try:
        return status("PASS", **operation())
    except FileNotFoundError as exc:
        return status("BLOCKED", error=str(exc))
    except (ValueError, ArithmeticError, KeyError) as exc:
        return status("FAILED", error=str(exc))


def repository_index(inputs, paths):
    if prerequisite(inputs, "benchmark"):
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    return load_benchmark(paths["benchmark"])


def training_key(source, inputs, name):
    keys = {*FULL, "qlib", "benchmark"}
    if name == "reserve":
        keys = {"reserve", "qlib", "benchmark"}
    elif name in FULL or name == "later":
        keys = {"course" if name == "later" else name, "qlib", "benchmark"}
    return digest(
        {
            "source": identity(source),
            "inputs": {k: inputs[k].get("digest") for k in sorted(keys) if k in inputs},
            "window": name,
        }
    )


def development(check, paths, windows, out, cfg, resume, archive):
    from .v2_evaluation import probability_report, rolling_market_probabilities, screen_candidates

    path = out / "development.json"
    source, inputs = check["source"], check["inputs"]
    key = training_key(source, inputs, "development")
    result = {
        "status": "BLOCKED",
        "source": source,
        "key": key,
        "v1": {},
        "windows": {},
        "regime": status("BLOCKED", reason="Complete continuous panel and H00300 required"),
        "registered_challengers": list(CANDIDATES),
    }
    if path.exists():
        prior = read_json(path)
        if not resume:
            raise ValueError("Use --resume to reuse an existing run directory")
        for name, prior_key in prior.get("window_keys", {}).items():
            if prior_key == training_key(source, inputs, name):
                for group in ("v1", "windows"):
                    if name in prior[group]:
                        result[group][name] = prior[group][name]
                continue
            directory = out / "development" / name
            if (
                any(directory.glob("*/checkpoints/*"))
                or prior["v1"].get(name, {}).get("status") == "PASS"
            ):
                raise ValueError("Inputs or source changed for an existing run. Use a new --out")
    result["window_keys"] = {
        name: training_key(source, inputs, name) for name in (*FULL, "continuous", "later")
    }
    index = repository_index(inputs, paths)
    libraries = source["environment"]["libraries"]

    for name in (*FULL, "later"):
        if result["v1"].get(name, {}).get("status") == "PASS":
            continue
        print(name, "V1", flush=True)

        def reproduce(name=name):
            panel, audit = panel_for(name, windows, paths, inputs)
            arms = legacy_window(panel, name, windows[name], cfg, index, out / "v1" / name, archive)
            return {"arms": arms, "audit": audit}

        entry = maybe_run(reproduce)
        if "arms" in entry and any(arm["status"] != "PASS" for arm in entry["arms"].values()):
            entry["status"] = "FAILED"
        result["v1"][name] = entry
        save_json(path, result)

    regime = None
    expert = False
    continuous = None
    try:
        continuous, continuous_audit = panel_for("continuous", windows, paths, inputs)
        regime = known_state(continuous, index)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        result["regime"] = status("BLOCKED", reason=str(exc))
    if regime is not None:
        probabilities = rolling_market_probabilities(regime, seed=cfg.seed)
        save_csv(probabilities.reset_index(), out / "development" / "regime-probabilities.csv")
        window_reports = {
            name: probability_report(probabilities, windows[name]["start"], windows[name]["end"])
            for name in FULL
        }
        expert = sum(item["brier_improved"] for item in window_reports.values()) >= 2
        result["regime"] = status("PASS", windows=window_reports, expert_admitted=expert)
    result["expert"] = status(
        "READY" if expert else "SKIPPED",
        reason=(None if expert else "At least two development windows must improve Brier"),
    )
    save_json(path, result)

    for name in (*FULL, "continuous"):
        print(name, "V2", flush=True)
        previous = result["windows"].get(name, {})
        if (
            previous.get("status") == "PASS"
            and (not expert or "B2-EXPERT-H10" in previous["models"])
            and not any(item["status"] == "FAILED" for item in previous.get("models", {}).values())
        ):
            continue

        def new_models(name=name):
            if name == "continuous" and continuous is not None:
                panel, audit = continuous, continuous_audit
            else:
                panel, audit = panel_for(name, windows, paths, inputs)
            market = regime if regime is not None else known_state(panel, index)
            window = model_window(
                panel,
                name,
                windows,
                cfg,
                index,
                out / "development" / name,
                result["window_keys"][name],
                resume,
                available=libraries,
                regime=market,
                expert=expert,
            )
            return {**window, "audit": audit}

        result["windows"][name] = maybe_run(new_models)
        save_json(path, result)

    allow = (
        all(result["v1"].get(n, {}).get("status") == "PASS" for n in FULL)
        and result["v1"].get("later", {}).get("status") != "FAILED"
        and all(
            result["windows"].get(n, {}).get("models", {}).get(BASELINE, {}).get("status") == "PASS"
            and result["windows"][n]["models"].get("B2-H10", {}).get("status") == "PASS"
            and result["windows"][n]["models"][BASELINE]["benchmark"]["status"] == "PASS"
            and result["windows"][n]["predictions"].get("summary", {}).get("complete_weeks", 0) > 0
            for n in (*FULL, "continuous")
        )
    )
    model_keys = (BASELINE, *CANDIDATES)
    metrics = {
        model: {
            name: result["windows"]
            .get(name, {})
            .get("models", {})
            .get(model, {})
            .get("metrics", {})
            for name in (*FULL, "continuous")
        }
        for model in model_keys
    }
    result["selection"] = screen_candidates(
        metrics,
        windows=FULL,
        weak_window="earlier",
        reference=BASELINE,
        allow_selection=allow,
    )
    executed = [
        (name, m)
        for name, window in result["windows"].items()
        for m, data in window.get("models", {}).items()
        if data["status"] == "PASS"
    ]
    result["successful_model_window_runs"] = len(executed)
    result["selection_allowed"] = allow
    result["status"] = "PASS" if allow else "BLOCKED"
    save_json(path, result)
    return result


def development_pressures(dev, selected, paths, windows, out, cfg, inputs, index):
    """Stress the already frozen challenger without fitting any new parameters."""
    pressures = {}
    for window in (*FULL, "continuous"):
        metrics = dev["windows"][window]["models"][selected]["metrics"]
        if {"20", "delay"}.issubset(metrics):
            stresses = metrics
        else:
            root = out / "development" / window / selected
            score_file = root / "scores.csv"
            expected = dev["windows"][window]["models"][selected]["scores_sha256"]
            if digest(score_file.read_bytes()) != expected:
                raise ValueError(f"Frozen score table was modified for {window}")
            scores = pd.read_csv(
                score_file, parse_dates=["date", "trained_through"], float_precision="round_trip"
            )
            panel, _ = panel_for(window, windows, paths, inputs)
            stresses, _, _ = evaluations(
                panel,
                scores,
                cfg,
                "B2",
                index,
                out / "pressure" / window / selected,
                scenarios=("20", "delay"),
            )
        for scenario in ("20", "delay"):
            pressures[f"{window}/{scenario}"] = {
                **stresses[scenario]["pressure"],
                "net_return": stresses[scenario]["net_return"],
                "cost_cny": stresses[scenario]["cost_cny"],
            }
    return pressures


def locked_test(check, config_path, paths, windows, out, cfg, resume, *, freeze_only=False):
    from .v2_evaluation import reserve_gate

    path = out / "locked-test.json"
    freeze_path = out / "freeze.json"
    development_path = out / "development.json"
    if not development_path.is_file():
        result = status("NOT_RUN", reason="Development evidence required")
        save_json(path, result)
        return result
    dev = read_json(development_path)
    if not dev.get("selection_allowed"):
        result = status("BLOCKED", reason="V1, development replays, or H00300 not verified")
        save_json(path, result)
        return result
    if dev["key"] != training_key(check["source"], check["inputs"], "development"):
        raise ValueError("Current source or development data differ from selection evidence")
    selected = dev["selection"]["selected"]
    proposed = {
        "source": identity(check["source"]),
        "commit": check["source"]["commit"],
        "development_result_sha256": digest(development_path.read_bytes()),
        "candidate": selected,
        "fallback_check": "B2-H10" if selected is None else None,
        "successful_model_window_runs": dev["successful_model_window_runs"],
        "protocol": "docs/v2-protocol.md",
        "thresholds": {"max_drawdown_exclusive": 0.30, "required_dev_wins": 2},
    }
    if freeze_path.is_file():
        frozen = read_json(freeze_path)
        if identity(frozen) != identity(proposed):
            raise ValueError("Frozen candidate or development evidence changed")
        if path.is_file():
            existing = read_json(path)
            if existing["status"] == "PASS":
                if not resume:
                    raise ValueError("Locked history was already evaluated")
                return existing
    else:
        save_json(freeze_path, proposed)
    if freeze_only:
        return status("PASS", candidate=selected)
    reserve = describe_run(config_path, paths, out, include_reserve=True)
    inputs, source = reserve["inputs"], reserve["source"]
    missing = prerequisite(inputs, "reserve", "qlib", "benchmark")
    if missing:
        result = status("BLOCKED", reason="Missing or unverified " + ", ".join(missing))
        save_json(path, result)
        return result
    index = repository_index(inputs, paths)
    key = training_key(source, inputs, "reserve")

    def run():
        panel, audit = panel_for("reserve", windows, paths, inputs)
        entry = model_window(
            panel,
            "reserve",
            windows,
            cfg,
            index,
            out / "reserve",
            key,
            resume,
            available=source["environment"]["libraries"],
            regime=known_state(panel, index),
            expert=selected == "B2-EXPERT-H10",
            reserve_candidate=selected,
        )
        return {**entry, "audit": audit, "candidate": selected}

    result = maybe_run(run)
    if result["status"] == "PASS":
        measures = result["models"]
        target_name = selected or "B2-H10"
        if any(measures.get(n, {}).get("status") != "PASS" for n in (BASELINE, target_name)):
            result["status"] = "FAILED"
        else:
            target = measures[target_name]["metrics"]
            pressures = {name: target[name]["pressure"] for name in ("20", "delay")}
            if selected is not None:
                pressures.update(
                    development_pressures(dev, selected, paths, windows, out, cfg, inputs, index)
                )
            result["reserve_gate"] = reserve_gate(
                measures[BASELINE]["metrics"],
                target,
                pressures=pressures,
                candidate_selected=selected is not None,
            )
            result["forward_validation"] = "待前向验证"
    save_json(path, result)
    return result


def main():
    from .v2_report import write_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v2.toml")
    parser.add_argument(
        "--stage",
        choices=("preflight", "development", "freeze", "locked-test", "report", "all"),
        default="all",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--archive", type=Path, help="Optional archived V1 score/ledger root")
    for option in (*FULL, "qlib", "benchmark", "reserve"):
        parser.add_argument("--" + option, type=Path)
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf8"))
    design, windows = config["design"], config["windows"]
    validate_design(design)
    cfg = Config(
        seed=design["seed"],
        train_days=design["train_days"],
        refit_weeks=design["refit_weeks"],
        top_k=design["top_k"],
        drawdown_limit=design["drawdown_limit"],
    )
    paths = {k: getattr(args, k) or ROOT / v for k, v in config["paths"].items()}
    if args.stage == "report":
        write_report(args.out)
        return
    check = describe_run(args.config, paths, args.out)
    if args.stage == "preflight":
        print(json.dumps({k: v["status"] for k, v in check["inputs"].items()}))
        return
    if args.stage in ("all", "development"):
        development(check, paths, windows, args.out, cfg, args.resume, args.archive)
    if args.stage in ("all", "freeze", "locked-test"):
        locked_test(
            check,
            args.config,
            paths,
            windows,
            args.out,
            cfg,
            args.resume,
            freeze_only=args.stage == "freeze",
        )
    if args.stage == "all":
        write_report(args.out)


def validate_design(design):
    registered = {
        "seed": 42,
        "train_days": 126,
        "long_train_days": 252,
        "horizons": [5, 10, 20],
        "refit_weeks": 4,
        "top_k": 30,
        "drawdown_limit": 0.30,
        "slippage_bps": [5, 10, 20],
        "delay_sessions": 1,
        "bootstrap_repeats": 3000,
        "daily_blocks": [20, 40],
        "weekly_blocks": [4, 8],
        "expert_min_days": 60,
        "algorithm_threads": 1,
        "tree_count": 60,
        "algorithms": ["lightgbm", "xgboost", "catboost"],
    }
    if design != registered:
        raise ValueError("Design differs from the preregistered V2 settings")


if __name__ == "__main__":
    sys.exit(main())
