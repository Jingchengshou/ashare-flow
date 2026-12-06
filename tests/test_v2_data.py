import csv
import hashlib
import json

import pytest

from ashare_flow.v2_data import (
    _benchmark_preflight,
    _snapshot_days,
    _tree,
    _weight_covers,
    preflight,
)


def test_pinned_git_tree_rejects_substituted_blob(tmp_path):
    blob = "01" * 20
    contents = b"100644 20190102.csv\0" + bytes.fromhex(blob)
    pinned = hashlib.sha1(
        f"tree {len(contents)}\0".encode() + contents, usedforsecurity=False
    ).hexdigest()
    entry = {"type": "blob", "mode": "100644", "path": "20190102.csv", "sha": blob}
    payload = {"sha": pinned, "truncated": False, "tree": [entry]}
    path = tmp_path / "daily.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert _tree(path, pinned) == {"20190102.csv": blob}
    entry["sha"] = "02" * 20
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="digest disagrees"):
        _tree(path, pinned)


def test_benchmark_checks_official_trading_dates_and_stable_scope_digest(tmp_path):
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    payload = {
        "code": "200",
        "success": True,
        "data": [
            {"indexCode": "H00300", "tradeDate": day, "close": close}
            for day, close in [("20230103", 10.00), ("20230104", 11.1), ("20230105", 12)]
        ],
    }
    (metadata / "H00300-20230103-20230105.json").write_text(json.dumps(payload), encoding="utf-8")
    path = tmp_path / "H00300.csv"

    def write(rows):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["date", "close"])
            writer.writerows(rows)

    rows = [("2023-01-03", "10.0000"), ("2023-01-05", "12")]
    expected = ["20230103", "20230105"]
    write(rows)
    original = _benchmark_preflight(path, expected, metadata)
    assert original["status"] == "READY"
    assert original["verified_sessions"] == 2
    write([("2018-12-28", "7"), *rows])
    extended = _benchmark_preflight(path, expected, metadata)
    assert original["digest"] == extended["digest"]
    assert original["file_sha256"] != extended["file_sha256"]
    write([rows[0], ("2023-01-04", "11.1"), rows[1]])
    assert _benchmark_preflight(path, expected, metadata)["status"] == "BLOCKED"
    write([rows[0], ("2023-01-05", "12.5")])
    assert _benchmark_preflight(path, expected, metadata)["mismatched"] == ["2023-01-05"]


def test_membership_requires_prior_snapshot_and_reserve_not_read_by_default(tmp_path):
    assert not _weight_covers(["20230103"], ["20230103"])
    assert _weight_covers(["20230103"], ["20221230", "20230103"])
    assert not _weight_covers(["20230103"], ["20221101"])
    missing = preflight(tmp_path)["inputs"]
    assert missing["reserve"]["status"] == "NOT_RUN"
    assert all(missing[key]["status"] == "BLOCKED" for key in ("course", "qlib", "benchmark"))


def test_monthly_file_can_hold_multiple_complete_snapshots(tmp_path):
    path = tmp_path / "202003_000300.SH.csv"
    days = ["20200302", "20200331"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index_code", "con_code", "trade_date", "weight"])
        writer.writerows(
            ("000300.SH", f"{i:06}.SZ", day, "0.3") for day in days for i in range(300)
        )
    assert _snapshot_days(path, "202003") == days
    with path.open("a", encoding="utf-8") as stream:
        stream.write("000300.SH,000001.SZ,20200302,0.3\n")
    with pytest.raises(ValueError, match="Invalid CSI 300"):
        _snapshot_days(path, "202003")
