"""Frozen H5/LightGBM phase schedules and reusable point-in-time score bank."""

import argparse
import hashlib
import shutil
import tomllib
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .config import Config
from .features import BASE_FEATURES, FLOW_FEATURES, build_features
from .v2_data import preflight
from .v2_models import SCORE_KEYS, Schedule, common_schedule, label_panel_v2, walk_forward_v2
from .v2_replay import save_csv
from .v2_study import ROOT, digest, panel_for, read_json, save_json

ANCHOR = "2020-03-20"
TRAIN_DAYS = (126, 252)
PHASES = (0, 1, 2, 3)
INPUT_SCOPE = ("holdout", "earlier", "course", "qlib", "benchmark")
MODEL_FILES = ("objectives.py", "features.py", "v2_models.py", "v28_phase.py")
ARCHIVED_ARMS = {126: "B2-H5", 252: "B2-H5-252"}


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def phase_schedules(calendar, *, anchor=ANCHOR):
    """Offset only the refit phase; all arms share the late-start signal overlap."""
    base = common_schedule(calendar, train_days=252, horizons=(5,), start=anchor)
    if base.signals[0] != pd.Timestamp(anchor):
        raise ValueError("Registered V2 anchor must be an executable weekly signal")
    if len(base.signals) < len(PHASES):
        raise ValueError("History must contain all four registered phases")
    return {phase: Schedule(base.signals[phase:], base.signals[phase::4]) for phase in PHASES}


def scope_digest(inputs):
    missing = [key for key in INPUT_SCOPE if inputs.get(key, {}).get("status") != "READY"]
    if missing:
        raise FileNotFoundError(f"Missing or unverified V2 history inputs: {', '.join(missing)}")
    return digest({key: inputs[key]["digest"] for key in INPUT_SCOPE})


def _archive_reference(prior, input_digest):
    development_file = prior / "development.json"
    if not development_file.is_file():
        return {}
    public = read_json(ROOT / "docs/v2-summary.json")
    expected = public["freeze"]["development_result_sha256"]
    if _file_hash(development_file) != expected:
        raise ValueError("V2 archived development summary differs from the published freeze")
    if scope_digest(public["inputs"]) != input_digest:
        raise ValueError("Current input digests differ from the published V2 scope")
    return read_json(development_file)["windows"]["continuous"]["models"]


def _read_scores(path):
    return pd.read_csv(
        path,
        dtype={"symbol": str},
        parse_dates=["date", "trained_through"],
        float_precision="round_trip",
    )


def _candidate_keys(features, schedule):
    rows = features.date.isin(schedule.signals) & features.eligible
    rows &= features[BASE_FEATURES].notna().all(axis=1)
    return features.loc[rows, SCORE_KEYS].reset_index(drop=True)


def _verify_scores(scores, expected):
    if (
        not scores[SCORE_KEYS].equals(expected)
        or not np.isfinite(scores.score).all()
        or not scores.trained_through.le(scores.date).all()
    ):
        raise ValueError(
            "Score candidates, calendar, or label maturity differ from the V2.8 design"
        )


def _verify_refits(records, calendar, schedule, train_days):
    if len(schedule.refits) != len(records):
        raise ValueError("Recorded refit count differs from the assigned phase")
    for date, log in zip(schedule.refits, records, strict=True):
        last = calendar.get_loc(date) - 6
        first = last - train_days + 1
        if any(
            (
                log["refit_date"] != date.date().isoformat(),
                log["training_first"] != calendar[first].date().isoformat(),
                log["training_last"] != calendar[last].date().isoformat(),
                pd.Timestamp(log["last_label_end"]) > date,
                log["training_days"] != train_days,
                log["features"] != BASE_FEATURES + FLOW_FEATURES,
                log["target_horizon"] != 5,
                log["training_cutoff_horizon"] != 5,
                log["model"] != "lightgbm",
                log["model_version"] != version("lightgbm"),
                log["seed"] != 42,
                log["threads"] != 1,
            )
        ):
            raise ValueError(f"Unverified training window, phase, or provenance at {date.date()}")


def _verify_native_files(folder, records):
    count = 0
    for log in records:
        block = folder / "checkpoints" / log["refit_date"]
        if block.is_dir():
            if set(log.get("files", {})) != {"global.txt", "scores.csv"}:
                raise ValueError(f"Unexpected committed checkpoint files: {block.name}")
            for name, expected in log["files"].items():
                if _file_hash(block / name) != expected:
                    raise ValueError(f"Unverified native checkpoint file: {block.name}/{name}")
                count += 1
    return count


def _copy_scores(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        staged = Path(temporary.name)
    shutil.copyfile(source, staged)
    staged.replace(destination)


def build_phase_bank(panel, prior, out, *, input_digest, resume=True):
    """Train/reuse registered H5 arms and atomically persist a reusable score manifest."""
    prior, out = Path(prior), Path(out)
    archive = _archive_reference(prior, input_digest)
    calendar = pd.DatetimeIndex(panel.date.unique()).sort_values()
    schedules = phase_schedules(calendar)
    features = label_panel_v2(build_features(panel), calendar, horizons=(5,))
    shared_signals = schedules[3].signals
    model_sources = {name: _file_hash(Path(__file__).with_name(name)) for name in MODEL_FILES}
    manifest = {
        "input_sha256": input_digest,
        "model_sources_sha256": model_sources,
        "features": BASE_FEATURES + FLOW_FEATURES,
        "model": "lightgbm_M0",
        "lightgbm_version": version("lightgbm"),
        "model_config": asdict(Config()),
        "calendar": {
            "sessions": len(calendar),
            "start": calendar[0].date().isoformat(),
            "end": calendar[-1].date().isoformat(),
            "sha256": digest(list(calendar.strftime("%Y-%m-%d"))),
        },
        "common_signal_start": shared_signals[0].date().isoformat(),
        "common_signal_end": shared_signals[-1].date().isoformat(),
        "common_signal_count": len(shared_signals),
        "phases": {},
    }
    predictions = {}
    for phase, schedule in schedules.items():
        keys = _candidate_keys(features, schedule)
        phase_manifest = {
            "signals": list(schedule.signals.strftime("%Y-%m-%d")),
            "refits": list(schedule.refits.strftime("%Y-%m-%d")),
            "arms": {},
        }
        manifest["phases"][str(phase)] = phase_manifest
        predictions[phase] = {}
        for days in TRAIN_DAYS:
            destination = out / f"p{phase}" / f"d{days}"
            source = prior / "development" / "continuous" / ARCHIVED_ARMS[days]
            archived_score = source / "scores.csv"
            old_arm = archive.get(ARCHIVED_ARMS[days], {}) if phase == 0 else {}
            native_files = 0
            if old_arm and archived_score.is_file() and (source / "refits.json").is_file():
                if _file_hash(archived_score) != old_arm["scores_sha256"]:
                    raise ValueError(f"V2 frozen score SHA-256 mismatch: {source.name}")
                scores = _read_scores(archived_score)
                records = read_json(source / "refits.json")
                _verify_scores(scores, keys)
                _verify_refits(records, calendar, schedule, days)
                native_files = _verify_native_files(source, records)
                _copy_scores(archived_score, destination / "scores.csv")
                origin = "V2_REUSED"
            else:
                print(f"V2.8 phase {phase} H5/{days} training", flush=True)
                scores, records = walk_forward_v2(
                    features,
                    calendar,
                    replace(Config(), train_days=days),
                    True,
                    schedule=schedule,
                    checkpoints=destination / "checkpoints",
                    fingerprint=digest({"scope": input_digest, "sources": model_sources}),
                    resume=resume,
                )
                _verify_scores(scores, keys)
                _verify_refits(records, calendar, schedule, days)
                native_files = _verify_native_files(destination, records)
                save_csv(scores, destination / "scores.csv")
                if old_arm and _file_hash(destination / "scores.csv") != old_arm["scores_sha256"]:
                    raise ValueError(f"Regenerated V2 score SHA-256 mismatch: {source.name}")
                origin = "V2_8_WALK_FORWARD"
            save_json(destination / "refits.json", records)
            predictions[phase][days] = scores
            phase_manifest["arms"][str(days)] = {
                "origin": origin,
                "training_days": days,
                "score_rows": len(scores),
                "native_score_and_model_files_verified": native_files,
                "scores_sha256": _file_hash(destination / "scores.csv"),
                "refits_sha256": _file_hash(destination / "refits.json"),
            }
            print(f"V2.8 phase {phase} H5/{days} {origin} ({len(scores):,} scores)", flush=True)
    common_keys = None
    for arms in predictions.values():
        for scores in arms.values():
            comparable = scores.loc[scores.date.isin(shared_signals), SCORE_KEYS].reset_index(
                drop=True
            )
            if common_keys is not None and not common_keys.equals(comparable):
                raise ValueError(
                    "Phase score banks differ on common signal date and candidate pairs"
                )
            common_keys = comparable
    save_json(out / "manifest.json", manifest)
    return predictions, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v2-8.toml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    with (ROOT / config["v2_config"]).open("rb") as stream:
        saved = tomllib.load(stream)
    paths = {key: ROOT / val for key, val in saved["paths"].items()}
    inputs = preflight(paths["qlib"].parent, paths=paths)["inputs"]
    input_digest = scope_digest(inputs)
    panel, _ = panel_for("continuous", saved["windows"], paths, inputs)
    _, manifest = build_phase_bank(
        panel,
        ROOT / config["baseline"],
        ROOT / config["out"] / "phases",
        input_digest=input_digest,
        resume=args.resume,
    )
    print(f"V2.8 common first signal: {manifest['common_signal_start']}", flush=True)


if __name__ == "__main__":
    main()
