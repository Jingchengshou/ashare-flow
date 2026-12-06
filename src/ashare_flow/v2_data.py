"""Acquire and verify the fixed historical inputs for offline V2 research."""

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile

COURSE_REV = "6b245fa09cb628f3bcb812f0662bfef520e65fb4"
COURSE_API = "https://api.github.com/repos/Jessica-Zhangyj/dlquant/git"
COURSE_RAW = f"https://raw.githubusercontent.com/Jessica-Zhangyj/dlquant/{COURSE_REV}/data"
CALENDAR_SHA = "48cea045a6d348a2dc91bc077e34e1d9cae48120"
TREE_SHAS = {
    "daily": "0e5034d477178749260c52c9d47353accb7d2e7b",
    "moneyflow": "e0bac7332aeb2a948bdb47c04f70c3ff5213485b",
    "index_weight": "c9a867dde1daf7c21fc40ad7720f1159cc4e5f4f",
}
QLIB_REV = "ee0fa6b2299cb5e927d2df491888c84f6c9c027a"
QLIB_SHA256 = "50d6fbb35634eb858f0e665e4811cbcbdcaccfba1d1e0084e8b7227deae17757"
QLIB_PATH = f"datasets/joshuaxql/qlib_data/resolve/{QLIB_REV}/cn_data.zip"
CSI_API = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
WINDOWS = {
    "holdout": ("20190102", "20201231", "20181201"),
    "earlier": ("20210104", "20221230", "20201201"),
    "course": ("20230103", "20260612", "20221201"),
    "reserve": ("20160201", "20181228", "20160101"),
}
WEIGHT_NAME = re.compile(r"(\d{6})_000300\.SH\.csv\Z")
BENCHMARK_RAW = re.compile(r"H00300-(\d{8})-(\d{8})\.json\Z")


def _hash_file(path, *, git=False):
    sha256 = hashlib.sha256()
    git_sha = hashlib.sha1(usedforsecurity=False) if git else None
    if git_sha is not None:
        git_sha.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha256.update(chunk)
            if git_sha is not None:
                git_sha.update(chunk)
    return sha256.hexdigest(), git_sha.hexdigest() if git_sha is not None else None


def _tree(path, pinned_sha):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("sha") != pinned_sha or payload.get("truncated") is not False:
        raise ValueError(f"Incomplete or unpinned Git tree: {path.name}")
    entries = {}
    for entry in payload["tree"]:
        name = entry["path"]
        if (
            entry["mode"] != "100644"
            or entry["type"] != "blob"
            or not re.fullmatch(r"[0-9A-Za-z_.-]+\.csv", name)
            or name in entries
            or not re.fullmatch(r"[0-9a-f]{40}", entry["sha"])
        ):
            raise ValueError(f"Unexpected Git tree entry: {name}")
        entries[name] = entry["sha"]
    contents = b"".join(
        f"100644 {name}\0".encode() + bytes.fromhex(sha) for name, sha in sorted(entries.items())
    )
    found = hashlib.sha1(f"tree {len(contents)}\0".encode() + contents, usedforsecurity=False)
    if found.hexdigest() != pinned_sha:
        raise ValueError(f"Git tree digest disagrees: {path.name}")
    return entries


def _sessions(path, first, last):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["exchange"] == "SSE"]
    all_dates = [row["cal_date"] for row in rows]
    if len(set(all_dates)) != len(all_dates) or not all_dates:
        raise ValueError("SSE calendar dates are missing or duplicated")
    if min(all_dates) > first or max(all_dates) < last:
        raise ValueError(f"SSE calendar does not cover {first} to {last}")
    days = sorted(
        row["cal_date"]
        for row in rows
        if first <= row["cal_date"] <= last and row["is_open"] == "1"
    )
    if not days or [days[0], days[-1]] != [first, last]:
        raise ValueError(f"SSE study boundaries are not open sessions: {first} to {last}")
    return days


def _weight_months(first, last, files):
    return {
        match[1]: name
        for name in files
        if (match := WEIGHT_NAME.fullmatch(name)) and first[:6] <= match[1] <= last[:6]
    }


def _snapshot_days(path, month):
    snapshots = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            day, symbol = row["trade_date"], row["con_code"]
            if (
                row["index_code"] != "000300.SH"
                or not day.startswith(month)
                or not symbol
                or symbol in snapshots[day]
            ):
                raise ValueError(f"Invalid CSI 300 constituent snapshot: {path.name}")
            snapshots[day].add(symbol)
    if not snapshots or any(len(symbols) != 300 for symbols in snapshots.values()):
        raise ValueError(f"Incomplete CSI 300 constituent snapshot: {path.name}")
    for day in snapshots:
        date.fromisoformat(day)
    return sorted(snapshots)


def _weight_covers(days, snapshots):
    positions = iter(sorted(snapshots))
    previous, upcoming = None, next(positions, None)
    for day in days:
        while upcoming is not None and upcoming < day:
            previous, upcoming = upcoming, next(positions, None)
        if previous is None or (date.fromisoformat(day) - date.fromisoformat(previous)).days > 40:
            return False
    return True


def _window_preflight(root, key, trees):
    first, last, weight_start = WINDOWS[key]
    errors = []
    missing = {}
    count = {}
    files = {}
    bad_blobs = []
    days = []
    snapshots = []
    calendar = root / "trade_cal.csv"
    if not calendar.is_file():
        missing["calendar"] = ["trade_cal.csv"]
    else:
        files["trade_cal.csv"], blob = _hash_file(calendar, git=True)
        if blob != CALENDAR_SHA:
            errors.append("SSE calendar Git blob differs from the fixed course revision")
        try:
            days = _sessions(calendar, first, last)
        except (KeyError, ValueError) as exc:
            errors.append(str(exc))

    for kind in ("daily", "moneyflow", "index_weight"):
        tree = trees.get(kind, {})
        present = {p.name: p for p in (root / kind).glob("*.csv")}
        expected = [f"{day}.csv" for day in days]
        if kind == "index_weight":
            expected = list(_weight_months(weight_start, last, tree or present).values())
            extra = set(_weight_months(weight_start, last, present).values()) - set(expected)
            bad_blobs.extend(f"{kind}/{filename}" for filename in sorted(extra))
        missing[kind] = sorted(set(expected) - present.keys())
        count[kind] = {"present": len(expected) - len(missing[kind]), "expected": len(expected)}
        if not tree:
            errors.append(f"Pinned Git tree required: source-metadata/{kind}.json")
        for filename in sorted(set(expected) & present.keys()):
            path = present[filename]
            digest, blob = _hash_file(path, git=True)
            files[f"{kind}/{filename}"] = digest
            if tree and blob != tree.get(filename):
                bad_blobs.append(f"{kind}/{filename}")
            if kind == "index_weight":
                try:
                    snapshots.extend(_snapshot_days(path, WEIGHT_NAME.fullmatch(filename)[1]))
                except (ValueError, KeyError) as exc:
                    errors.append(str(exc))

    if not snapshots or not days or not _weight_covers(days, snapshots):
        errors.append("Point-in-time CSI 300 snapshot coverage is incomplete or stale")
    status = "READY" if not errors and not any(missing.values()) and not bad_blobs else "BLOCKED"
    digest = (
        hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() if files else None
    )
    return {
        "status": status,
        "path": str(root),
        "revision": COURSE_REV,
        "digest": digest,
        "first": first,
        "last": last,
        "sessions": len(days),
        "coverage": count,
        "missing": missing,
        "errors": errors,
        "mismatched_blobs": bad_blobs,
        "files": files,
    }, days


def _qlib_preflight(path):
    notes = []
    digest = None
    if not path.is_file():
        notes.append("Missing fixed Qlib archive")
    else:
        digest, _ = _hash_file(path)
        if digest != QLIB_SHA256:
            notes.append("Qlib archive SHA-256 differs from the registered value")
        else:
            with ZipFile(path) as archive:
                required = {"cn_data/calendars/day.txt", "cn_data/instruments/st.txt"}
                if not required.issubset(archive.namelist()):
                    notes.append("Qlib calendar or ST point-in-time intervals missing")
    return {
        "status": "BLOCKED" if notes else "READY",
        "path": str(path),
        "digest": digest,
        "revision": QLIB_REV,
        "expected_sha256": QLIB_SHA256,
        "errors": notes,
    }


def _csi_rows(raw):
    payload = json.loads(raw.read_text(encoding="utf-8-sig"))
    if payload.get("code") != "200" or not payload.get("success") or not payload.get("data"):
        raise ValueError(f"Official benchmark response invalid: {raw.name}")
    points = {}
    for row in payload["data"]:
        if row["indexCode"] != "H00300":
            raise ValueError(f"Incorrect benchmark identifier: {row['indexCode']}")
        day = date.fromisoformat(row["tradeDate"]).isoformat()
        close = _positive_close(row["close"])
        if day in points and points[day] != close:
            raise ValueError(f"Conflicting benchmark close: {day}")
        points[day] = close
    return points


def _positive_close(raw):
    try:
        close = Decimal(str(raw))
    except InvalidOperation as exc:
        raise ValueError("Benchmark close must be a positive number") from exc
    if not close.is_finite() or close <= 0:
        raise ValueError("Benchmark close must be a positive number")
    return close.normalize()


def _benchmark_preflight(path, days, metadata):
    expected = {date.fromisoformat(day).isoformat() for day in days}
    errors, points, raw_sources = [], {}, []
    official = {}
    min_day, max_day = min(expected, default=""), max(expected, default="")
    if expected:
        first, last = min(days), max(days)
        for raw in sorted(metadata.glob("H00300-*.json")):
            match = BENCHMARK_RAW.fullmatch(raw.name)
            if not match or match[1] > last or match[2] < first:
                continue
            try:
                for day, close in _csi_rows(raw).items():
                    if day not in expected:
                        continue
                    if day in official and close != official[day]:
                        raise ValueError(f"Conflicting H00300 official data for {day}")
                    official[day] = close
                raw_sources.append(raw.name)
            except (ValueError, KeyError, TypeError) as exc:
                errors.append(str(exc))
    else:
        errors.append("An exchange calendar is required to validate H00300 coverage")
    if not path.is_file():
        errors.append("Missing H00300 date,close CSV")
    else:
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != ["date", "close"]:
                    raise ValueError("Expected H00300 columns date,close")
                for row in reader:
                    day = row["date"]
                    if day not in expected:
                        if expected and min_day <= day <= max_day:
                            raise ValueError(f"H00300 contains a non-session date: {day}")
                        continue
                    if points and day <= next(reversed(points)):
                        raise ValueError(f"Duplicate or unordered H00300 date: {day}")
                    points[day] = _positive_close(row["close"])
        except (ValueError, KeyError) as exc:
            errors.append(str(exc))
    missing = sorted(expected - points.keys())
    missing_official = sorted(expected - official.keys())
    mismatched = sorted(
        day for day in points.keys() & official.keys() if points[day] != official[day]
    )
    if missing or missing_official or mismatched:
        errors.append("H00300 CSV does not cover or exactly match official trading-day closes")
    digest = hashlib.sha256(repr(list(points.items())).encode()).hexdigest() if points else None
    return {
        "status": "BLOCKED" if errors else "READY",
        "path": str(path),
        "source": CSI_API,
        "raw_sources": raw_sources,
        "file_sha256": _hash_file(path)[0] if path.is_file() else None,
        "digest": digest,
        "expected_sessions": len(expected),
        "verified_sessions": len(points.keys() & official.keys()) - len(mismatched),
        "missing": missing,
        "missing_official": missing_official,
        "mismatched": mismatched,
        "errors": errors,
    }


def preflight(data_root: Path, *, include_reserve=False, paths=None):
    """Validate provenance and coverage without reading reserve window files by default."""
    data_root = Path(data_root)
    paths = paths or {}
    metadata = data_root / "source-metadata"
    trees, errors, inputs, benchmark_days = {}, [], {}, set()
    for kind, sha in TREE_SHAS.items():
        try:
            trees[kind] = _tree(metadata / f"{kind}.json", sha)
        except (OSError, ValueError, KeyError) as exc:
            errors.append(str(exc))
    windows = [name for name in WINDOWS if include_reserve or name != "reserve"]
    for key in windows:
        path = Path(paths.get(key, data_root / key))
        inputs[key], days = _window_preflight(path, key, trees)
        if not days:
            calendar = metadata / "trade_cal.csv"
            if calendar.is_file() and _hash_file(calendar, git=True)[1] == CALENDAR_SHA:
                days = _sessions(calendar, *WINDOWS[key][:2])
        benchmark_days.update(days)
    if not include_reserve:
        inputs["reserve"] = {"status": "NOT_RUN", "reason": "Candidate freeze required"}
    inputs["qlib"] = _qlib_preflight(Path(paths.get("qlib", data_root / "cn_data.zip")))
    inputs["benchmark"] = _benchmark_preflight(
        Path(paths.get("benchmark", data_root / "H00300.csv")), benchmark_days, metadata
    )
    return {"inputs": inputs, "source_metadata_errors": errors}


def _fetch(url, path, verify, *, resume=False):
    """Commit an input to its final path only after its validation succeeds."""
    if path.is_file():
        try:
            verify(path)
            return
        except (ValueError, KeyError):
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    headers = {"User-Agent": "ashare-flow-v2-offline-research"}
    for attempt in range(3):
        count = part.stat().st_size if resume and part.exists() else 0
        if count:
            headers["Range"] = f"bytes={count}-"
        else:
            headers.pop("Range", None)
        try:
            with urlopen(Request(url, headers=headers), timeout=25) as response:
                append = count and response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(
                    f"bytes {count}-"
                ):
                    raise ValueError("Unexpected server download offset")
                with part.open("ab" if append else "wb") as stream:
                    shutil.copyfileobj(response, stream, 1 << 20)
            try:
                verify(part)
            except (ValueError, KeyError):
                part.unlink()
                raise
            part.replace(path)
            return
        except (OSError, ValueError, KeyError, HTTPError, URLError) as exc:
            if isinstance(exc, HTTPError) and exc.code in (403, 404):
                raise
            if attempt == 2:
                raise
            sleep(2**attempt)


def _require_digest(path, expected, *, git=False):
    sha256, blob = _hash_file(path, git=git)
    if (blob if git else sha256) != expected:
        raise ValueError(f"Checksum mismatch: {path.name}")


def _calendar(metadata):
    path = metadata / "trade_cal.csv"
    _fetch(
        f"{COURSE_RAW}/trade_cal.csv", path, lambda p: _require_digest(p, CALENDAR_SHA, git=True)
    )
    return path


def _metadata(metadata):
    def download_tree(item):
        kind, digest = item
        path = metadata / f"{kind}.json"
        _fetch(f"{COURSE_API}/trees/{digest}", path, lambda p: _tree(p, digest))
        return kind, _tree(path, digest)

    with ThreadPoolExecutor(max_workers=3) as executor:
        trees = dict(executor.map(download_tree, TREE_SHAS.items()))
    return _calendar(metadata), trees


def _course_files(data_root, window, calendar, trees):
    first, last, weight_start = WINDOWS[window]
    days = _sessions(calendar, first, last)
    destination = data_root / window
    destination.mkdir(parents=True, exist_ok=True)
    target_calendar = destination / "trade_cal.csv"
    part = target_calendar.with_suffix(".csv.part")
    shutil.copyfile(calendar, part)
    part.replace(target_calendar)
    for kind, tree in trees.items():
        names = [f"{day}.csv" for day in days]
        if kind == "index_weight":
            names = list(_weight_months(weight_start, last, tree).values())
        for filename in names:
            if filename not in tree:
                raise ValueError(f"Fixed course revision lacks {kind}/{filename}")
            yield f"{kind}/{filename}", destination / kind / filename, tree[filename]


def _restore_course(data_root, windows, calendar, trees, workers, archive=None):
    files = [
        item for window in windows for item in _course_files(data_root, window, calendar, trees)
    ]

    def restore(item):
        relative, path, digest = item
        if archive is None:
            _fetch(f"{COURSE_RAW}/{relative}", path, lambda p: _require_digest(p, digest, git=True))
            return
        if path.is_file() and _hash_file(path, git=True)[1] == digest:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".csv.part")
        with (
            archive.open(f"dlquant-{COURSE_REV}/data/{relative}") as source,
            part.open("wb") as out,
        ):
            shutil.copyfileobj(source, out)
        _require_digest(part, digest, git=True)
        part.replace(path)

    failures = []
    completed = 0

    def attempt(item):
        try:
            restore(item)
        except (OSError, ValueError, KeyError) as exc:
            return str(item[1].relative_to(data_root)), str(exc)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for failure in executor.map(attempt, files):
            completed += 1
            if failure is not None:
                failures.append(failure)
            if completed % 100 == 0:
                print(
                    f"Course files checked {completed}/{len(files)}; failures {len(failures)}",
                    flush=True,
                )
    if failures:
        failed = data_root / "source-metadata" / "course-download-errors.json"
        failed.write_text(json.dumps(dict(failures), indent=2), encoding="utf-8")
        raise ValueError(f"{len(failures)} course files failed; see {failed}")


def _restore_benchmark(data_root, windows, calendar):
    metadata = data_root / "source-metadata"
    path = data_root / "H00300.csv"
    existing = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            existing = {
                row["date"]: _positive_close(row["close"]) for row in csv.DictReader(stream)
            }
    periods = [WINDOWS[window][:2] for window in windows]
    first, last = min(x[0] for x in periods), max(x[1] for x in periods)
    all_days = _sessions(calendar, first, last)
    for start, end in periods:
        query = urlencode({"indexCode": "H00300", "startDate": start, "endDate": end})
        raw = metadata / f"H00300-{start}-{end}.json"
        expected = {date.fromisoformat(day).isoformat() for day in all_days if start <= day <= end}

        def verify(response, expected=expected):
            missing = expected - _csi_rows(response).keys()
            if missing:
                raise ValueError(
                    f"Official H00300 response misses {len(missing)} exchange sessions"
                )

        _fetch(f"{CSI_API}?{query}", raw, verify)
        existing.update({day: close for day, close in _csi_rows(raw).items() if day in expected})
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".csv.part")
    with part.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["date", "close"])
        writer.writerows((day, format(close, "f")) for day, close in sorted(existing.items()))
    part.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--windows", nargs="+", choices=WINDOWS, default=["holdout", "earlier", "course"]
    )
    parser.add_argument(
        "--only",
        choices=["metadata", "course", "weights", "qlib", "benchmark", "audit"],
        required=True,
    )
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=12)
    parser.add_argument(
        "--course-zip", type=Path, help="Optional fixed revision GitHub ZIP cached locally"
    )
    parser.add_argument(
        "--qlib-mirror", action="store_true", help="Use hf-mirror.com with the same SHA-256"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/v2/data-manifest.json"))
    args = parser.parse_args(argv)
    metadata = args.data_root / "source-metadata"
    if args.only in ("metadata", "course", "weights"):
        calendar, trees = _metadata(metadata)
        if args.only == "weights":
            trees = {"index_weight": trees["index_weight"]}
        if args.only != "metadata":
            if args.course_zip is not None:
                with ZipFile(args.course_zip) as archive:
                    _restore_course(
                        args.data_root, args.windows, calendar, trees, args.workers, archive
                    )
            else:
                _restore_course(args.data_root, args.windows, calendar, trees, args.workers)
    elif args.only == "qlib":
        host = "hf-mirror.com" if args.qlib_mirror else "huggingface.co"
        path = args.data_root / "cn_data.zip"
        _fetch(
            f"https://{host}/{QLIB_PATH}",
            path,
            lambda p: _require_digest(p, QLIB_SHA256),
            resume=True,
        )
    elif args.only == "benchmark":
        _restore_benchmark(args.data_root, args.windows, _calendar(metadata))
    else:
        result = preflight(args.data_root, include_reserve="reserve" in args.windows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print({key: value["status"] for key, value in result["inputs"].items()})


if __name__ == "__main__":
    main()
