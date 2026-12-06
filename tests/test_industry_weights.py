from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from ashare_flow.industry_weights import benchmark_weights


@pytest.fixture
def data(tmp_path):
    directory = tmp_path / "index_weight"
    directory.mkdir()
    path = directory / "202401_000300.SH.csv"
    symbols = ["300001.SZ", "688001.SH"] + [f"{600000 + i}.SH" for i in range(298)]
    first = pd.DataFrame(
        {
            "trade_date": 20240102,
            "con_code": symbols,
            "index_code": "000300.SH",
            "weight": [5.3, 5.31] + [0.3] * 298,
        }
    )
    first.to_csv(path, index=False)
    archive = tmp_path / "test.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("cn_data/industry/801010.SI.txt", "300001.SZ 2023-01-01 2024-01-11\n")
        z.writestr(
            "cn_data/industry/801020.SI.txt",
            "300001.SZ 2024-01-12 2024-12-31\n688001.SH 2023-01-01 2024-12-31\n",
        )
    return tmp_path, archive, path, first


def test_full_index_lagged_weights_but_current_industry_and_unknowns(data):
    root, archive, path, first = data
    second = first.assign(trade_date=20240112)
    second.loc[0, "con_code"] = "600999.SH"
    pd.concat([first, second]).to_csv(path, index=False)
    dates = pd.to_datetime(["2024-01-11", "2024-01-12", "2024-01-15"])
    weights = benchmark_weights(root, archive, dates[::-1])
    assert weights[dates[0]] == pytest.approx(
        {"801010.SI": 5.3 / 100.01, "801020.SI": 5.31 / 100.01, "unknown": 89.4 / 100.01}
    )
    assert weights[dates[1]] == pytest.approx(
        {"801020.SI": 10.61 / 100.01, "unknown": 89.4 / 100.01}
    )
    assert weights[dates[2]] == pytest.approx(
        {"801020.SI": 5.31 / 100.01, "unknown": 94.7 / 100.01}
    )
    for result in weights.values():
        assert sum(result.values()) == pytest.approx(1)
    # Even a partial snapshot dated on the signal must have no effect yet.
    pd.concat([first, second.iloc[:5]]).to_csv(path, index=False)
    assert benchmark_weights(root, archive, dates[:2]) == {d: weights[d] for d in dates[:2]}
    with pytest.raises(ValueError, match="300 distinct"):
        benchmark_weights(root, archive, dates)


def test_snapshot_staleness_in_calendar_days_and_no_initial_backfill(data):
    root, archive, _, _ = data
    origin = pd.Timestamp("2024-01-02")
    last = origin + pd.Timedelta(days=40)
    assert last in benchmark_weights(root, archive, pd.DatetimeIndex([last]))
    for day in [origin, last + pd.Timedelta(days=1)]:
        with pytest.raises(ValueError, match="Missing or stale"):
            benchmark_weights(root, archive, pd.DatetimeIndex([day]))
    with pytest.raises(ValueError, match="unique signal dates"):
        benchmark_weights(root, archive, pd.DatetimeIndex([last, last]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("con_code", "688001.SH"),
        ("con_code", None),
        ("weight", 0.0),
        ("weight", -0.1),
        ("weight", np.nan),
        ("weight", np.inf),
        ("weight", 9.0),
        ("index_code", "000905.SH"),
    ],
)
def test_bad_snapshot_rejected(data, field, value):
    root, archive, path, first = data
    first.loc[0, field] = value
    first.to_csv(path, index=False)
    with pytest.raises(ValueError):
        benchmark_weights(root, archive, pd.to_datetime(["2024-01-05"]))
