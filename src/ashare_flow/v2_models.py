"""Calendar-aligned V2 targets, shared walk-forward and resumable model fits."""

import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .features import BASE_FEATURES, FLOW_FEATURES
from .objectives import fit_objective

HORIZONS = (5, 10, 20)
ALGORITHMS = ("lightgbm", "xgboost", "catboost")
SCORE_KEYS = ["date", "symbol"]


class MissingAlgorithm(ImportError):
    """A registered algorithm cannot run in the current environment."""


def _calendar(values) -> pd.DatetimeIndex:
    dates = pd.DatetimeIndex(values)
    if (
        not len(dates)
        or dates.hasnans
        or dates.tz is not None
        or not dates.is_monotonic_increasing
        or not dates.is_unique
        or not dates.equals(dates.normalize())
    ):
        raise ValueError("Expected a complete, ascending and unique exchange-date calendar")
    return dates


def label_panel_v2(features, calendar, horizons=HORIZONS):
    """Append calendar-based labels using today's eligible pool and future realized opens.

    Data adapters supply explicit valuation rows through suspensions and exits. A gap
    after listing is an input failure. Future trading flags never filter the pool.
    """
    calendar = _calendar(calendar)
    if not horizons or not set(horizons).issubset(HORIZONS):
        raise ValueError("Expected registered horizons H5, H10 or H20")
    frame = features.sort_values(SCORE_KEYS, ignore_index=True).copy()
    if frame.empty or frame.symbol.isna().any() or frame.duplicated(SCORE_KEYS).any():
        raise ValueError("Expected unique nonempty date and symbol rows")
    sessions = pd.Series(calendar.get_indexer(frame.date), index=frame.index)
    if not pd.DatetimeIndex(frame.date.unique()).equals(calendar):
        raise ValueError("Panel sessions differ from the exchange calendar")
    coverage = sessions.groupby(frame.symbol, sort=False).agg(["min", "size"])
    missing = coverage.loc[coverage["min"] + coverage["size"] != len(calendar)]
    if not missing.empty:
        raise ValueError(f"Missing post-listing sessions for {list(missing.index[:5])}")

    prices = (frame.open * frame.adj_factor).set_axis(
        pd.MultiIndex.from_arrays([sessions, frame.symbol])
    )
    if not np.isfinite(prices).all() or not prices.gt(0).all():
        raise ValueError("Expected positive and finite adjusted daily opens")
    if frame.eligible.isna().any() or not frame.eligible.isin([True, False]).all():
        raise ValueError("Expected an explicit, point-in-time eligibility flag for every row")

    def open_after(offset):
        keys = pd.MultiIndex.from_arrays([sessions + offset, frame.symbol])
        return prices.reindex(keys).to_numpy()

    entry = open_after(1)
    for horizon in horizons:
        exit_session = sessions + horizon + 1
        # Reindex by session position to preserve NaT for labels beyond the archive.
        frame[f"label_end_h{horizon}"] = pd.Series(calendar).reindex(exit_session).array
        returns = pd.Series(open_after(horizon + 1) / entry - 1).where(frame.eligible.astype(bool))
        frame[f"target_h{horizon}"] = returns - returns.groupby(frame.date).transform("mean")
    return frame


@dataclass(frozen=True)
class Schedule:
    signals: pd.DatetimeIndex
    refits: pd.DatetimeIndex


def common_schedule(calendar, *, train_days, horizons, refit_weeks=4, start=None, end=None):
    """Anchor all variants to the first shared feasible weekly close, then every fourth week."""
    dates = _calendar(calendar)
    if train_days < 1 or refit_weeks < 1 or not horizons or not set(horizons).issubset(HORIZONS):
        raise ValueError(
            "Expected positive training windows, refit cadence and registered horizons"
        )
    weeks = dates.to_period("W-FRI")
    positions = np.flatnonzero(weeks[:-1] != weeks[1:])
    # The earliest return/volume feature requires 20 prior exchange sessions.
    first = 20 + train_days + max(horizons)
    signals = dates[positions[positions >= first]]
    if start is not None:
        signals = signals[signals >= pd.Timestamp(start)]
    if end is not None:
        signals = signals[signals <= pd.Timestamp(end)]
    if not len(signals):
        raise ValueError("No executable signal after shared feature and label warm-up")
    return Schedule(signals, signals[::refit_weeks])


def _algorithm_version(name):
    if name not in ALGORITHMS:
        raise ValueError(f"Unregistered algorithm: {name}")
    try:
        return version(name)
    except PackageNotFoundError as exc:
        raise MissingAlgorithm(f"{name} is required for this variant") from exc


def _fit(train, cols, cfg, algorithm):
    if algorithm == "lightgbm":
        return fit_objective(train, cols, cfg, "M0")
    if algorithm == "xgboost":
        from xgboost import XGBRegressor

        model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=60,
            max_depth=3,
            learning_rate=0.045,
            min_child_weight=40,
            reg_lambda=10,
            tree_method="hist",
            max_bin=256,
            device="cpu",
            n_jobs=1,
            random_state=cfg.seed,
        )
    else:
        from catboost import CatBoostRegressor

        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=60,
            depth=3,
            learning_rate=0.045,
            l2_leaf_reg=10,
            border_count=128,
            random_strength=0,
            bootstrap_type="No",
            boosting_type="Plain",
            task_type="CPU",
            thread_count=1,
            random_seed=cfg.seed,
            verbose=False,
            allow_writing_files=False,
        )
    return model.fit(train[cols], train.target)


def _file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _write_checkpoint(folder, scores, models, algorithm, record):
    """Publish each refit atomically after writing all of its models and scores."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v2-", dir=folder.parent) as temp:
        staging = Path(temp)
        suffix = {"lightgbm": "txt", "xgboost": "json", "catboost": "cbm"}[algorithm]
        for name, model in models.items():
            native = model.booster_ if algorithm == "lightgbm" else model
            native.save_model(str(staging / f"{name}.{suffix}"))
        scores.to_csv(
            staging / "scores.csv", index=False, float_format="%.17g", lineterminator="\n"
        )
        record["files"] = {p.name: _file_hash(p) for p in sorted(staging.iterdir())}
        (staging / "refit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
        staging.rename(folder)


def _read_checkpoint(folder, expected, candidates):
    record = json.loads((folder / "refit.json").read_text(encoding="utf8"))
    files = record.get("files", {})
    if (
        record.get("checkpoint_id") != expected
        or "scores.csv" not in files
        or not files.keys() - {"scores.csv"}
        or any(
            Path(name).name != name or _file_hash(folder / name) != sha
            for name, sha in files.items()
        )
    ):
        raise ValueError(f"Checkpoint provenance or file hash mismatch at {folder.name}")
    scores = pd.read_csv(
        folder / "scores.csv",
        dtype={"symbol": str},
        parse_dates=["date", "trained_through"],
        float_precision="round_trip",
    )
    if (
        not scores[SCORE_KEYS].equals(candidates[SCORE_KEYS])
        or not np.isfinite(scores.score).all()
        or not scores.trained_through.le(scores.date).all()
    ):
        raise ValueError(f"Invalid cached predictions at {folder.name}")
    return scores, record


def _normalize_states(states, calendar):
    if states is None:
        return None
    dates = pd.DatetimeIndex(states.index)
    if dates.hasnans or not dates.is_unique:
        raise ValueError("Expected unique and valid expert state dates")
    aligned = states.set_axis(dates).reindex(calendar)
    values = aligned.map({True: "strong", False: "weak", "strong": "strong", "weak": "weak"})
    if not values.isna().equals(aligned.isna()):
        raise ValueError("Expected strong, weak or missing expert state")
    return values


def _predict(train, today, cols, cfg, algorithm, states, min_expert_days):
    models = {"global": _fit(train, cols, cfg, algorithm)}
    assignments = pd.Series("global", index=today.index)
    expert_stats = {}
    if states is not None:
        train_states = train.index.map(states)
        for name in ("weak", "strong"):
            subset = train.loc[train_states == name]
            training_days = subset.index.nunique()
            eligible = (
                training_days >= min_expert_days
                and len(subset) >= 40
                and subset.symbol.nunique() >= 2
                and ("flow_1d" not in cols or subset.flow_1d.notna().any())
            )
            if eligible:
                models[name] = _fit(subset, cols, cfg, algorithm)
                assignments.loc[today.date.map(states).eq(name)] = name
            expert_stats[name] = {
                "training_days": int(training_days),
                "training_rows": len(subset),
                "trained": bool(eligible),
            }
            if eligible:
                expert_stats[name].update(
                    training_first=str(subset.index.min().date()),
                    training_last=str(subset.index.max().date()),
                    last_label_end=str(subset.label_end.max().date()),
                )

    scores = today[SCORE_KEYS].copy()
    scores["score"] = np.nan
    scores["trained_through"] = train.label_end.max()
    for name, model in models.items():
        mask = assignments.eq(name)
        if mask.any():
            prediction_options = {"thread_count": 1} if algorithm == "catboost" else {}
            scores.loc[mask, "score"] = model.predict(today.loc[mask, cols], **prediction_options)
            if name != "global":
                scores.loc[mask, "trained_through"] = train.loc[
                    train_states == name
                ].label_end.max()
    if not np.isfinite(scores.score).all():
        raise ValueError("Non-finite model prediction")
    fallback = scores.loc[assignments.eq("global"), "date"].nunique() if states is not None else 0
    return scores, models, expert_stats, int(fallback)


def walk_forward_v2(
    frame,
    calendar,
    cfg: Config,
    with_flow,
    *,
    schedule: Schedule,
    algorithm="lightgbm",
    common_training_horizon=None,
    states=None,
    min_expert_days=60,
    checkpoints=None,
    fingerprint=None,
    resume=False,
):
    """Score each explicit weekly close, refitting only on eligible realized labels."""
    dates = _calendar(calendar)
    signals = _calendar(schedule.signals)
    refits = _calendar(schedule.refits)
    positions = dates.get_indexer(signals)
    cutoff = cfg.horizon if common_training_horizon is None else common_training_horizon
    algorithm_version = _algorithm_version(algorithm)
    if cfg.horizon not in HORIZONS or cutoff not in HORIZONS or cutoff < cfg.horizon:
        raise ValueError("Common training cutoff must be at least the registered target horizon")
    if (
        (positions < 20 + cfg.train_days + cutoff).any()
        or (positions >= len(dates) - 1).any()
        or not refits.equals(signals[:: cfg.refit_weeks])
    ):
        raise ValueError("Schedule does not match the calendar, warm-up or refit cadence")
    if checkpoints is not None and not fingerprint:
        raise ValueError("Provide a code/config/data fingerprint for checkpoints")
    if min_expert_days < 1:
        raise ValueError("Minimum expert training days must be positive")
    states = _normalize_states(states, dates)

    if frame.duplicated(SCORE_KEYS).any() or not pd.DatetimeIndex(frame.date.unique()).equals(
        dates
    ):
        raise ValueError(
            "Labeled data must be sorted with each exchange session and unique symbols"
        )
    cols = BASE_FEATURES + (FLOW_FEATURES if with_flow else [])
    pool = frame.loc[frame.eligible.astype(bool) & frame[BASE_FEATURES].notna().all(axis=1)]
    pool = pool.sort_values(SCORE_KEYS).set_index("date")
    if not signals.isin(pool.index).all():
        raise ValueError("A scheduled signal has no eligible symbol with observed base features")
    target = f"target_h{cfg.horizon}"
    maturity = f"label_end_h{cfg.horizon}"
    if checkpoints is not None:
        identity = _digest(
            {
                "input": fingerprint,
                "model": [algorithm, algorithm_version],
                "features": cols,
                "settings": asdict(cfg),
                "cutoff": cutoff,
                "calendar": list(dates.astype(str)),
                "schedule": list(signals.astype(str)),
                "expert_states": None if states is None else states.fillna("").tolist(),
                "min_expert_days": min_expert_days,
            }
        )
    groups, records = [], []
    for offset, refit_date in enumerate(refits):
        signal_dates = signals[offset * cfg.refit_weeks : (offset + 1) * cfg.refit_weeks]
        today = pool.loc[signal_dates.rename("date")].reset_index()
        folder = None if checkpoints is None else Path(checkpoints) / refit_date.date().isoformat()
        checkpoint_id = None if folder is None else _digest([identity, str(refit_date.date())])
        if folder is not None and folder.exists():
            if not resume:
                raise FileExistsError(f"Use resume for existing checkpoint {folder}")
            scores, record = _read_checkpoint(folder, checkpoint_id, today)
        else:
            last = dates.get_loc(refit_date) - cutoff - 1
            first = last - cfg.train_days + 1
            window = pool.loc[dates[first] : dates[last]]
            train = window.loc[window[maturity].le(refit_date) & window[target].notna()]
            train = train.rename(columns={maturity: "label_end", target: "target"})
            if (
                len(train) < 40
                or train.symbol.nunique() < 2
                or train.index.nunique() != cfg.train_days
            ):
                raise ValueError(f"Incomplete eligible training window at {refit_date.date()}")
            if with_flow and train.flow_1d.isna().all():
                raise ValueError(
                    "B2 requires observed historical large-order flow in each training window"
                )
            scores, models, expert_stats, fallback = _predict(
                train, today, cols, cfg, algorithm, states, min_expert_days
            )
            record = {
                "checkpoint_id": checkpoint_id,
                "refit_date": str(refit_date.date()),
                "training_first": str(train.index.min().date()),
                "training_last": str(train.index.max().date()),
                "last_label_end": str(train.label_end.max().date()),
                "training_days": int(train.index.nunique()),
                "training_rows": len(train),
                "target_horizon": cfg.horizon,
                "training_cutoff_horizon": cutoff,
                "features": cols,
                "model": algorithm,
                "model_version": algorithm_version,
                "seed": cfg.seed,
                "threads": 1,
                "expert_stats": expert_stats,
                "fallback_signal_weeks": fallback,
                "score_sha256": hashlib.sha256(
                    scores.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode(
                        "utf8"
                    )
                ).hexdigest(),
            }
            if folder is not None:
                _write_checkpoint(folder, scores, models, algorithm, record)
        groups.append(scores)
        records.append(record)
    return pd.concat(groups, ignore_index=True), records


def fuse_horizons(h5, h10):
    """Equal-weight H5/H10 average-percentile fusion on identical weekly candidates."""
    left, right = [table.sort_values(SCORE_KEYS, ignore_index=True) for table in (h5, h10)]
    if (
        left.empty
        or left.duplicated(SCORE_KEYS).any()
        or not left[SCORE_KEYS].equals(right[SCORE_KEYS])
        or not np.isfinite(left.score).all()
        or not np.isfinite(right.score).all()
        or not left.trained_through.le(left.date).all()
        or not right.trained_through.le(right.date).all()
    ):
        raise ValueError("Fusion requires matching candidate, signal and maturity calendars")
    ranks = [
        table.groupby("date").score.rank(method="average", pct=True) for table in (left, right)
    ]
    left["score"] = (ranks[0] + ranks[1]) / 2
    left["trained_through"] = left.trained_through.where(
        left.trained_through >= right.trained_through, right.trained_through
    )
    return left.sort_values(
        ["date", "score", "symbol"], ascending=[True, False, True], ignore_index=True
    )
