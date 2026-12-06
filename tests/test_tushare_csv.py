import pandas as pd
import pytest

from ashare_flow.data import FLOWS, load_panel
from ashare_flow.tushare_csv import convert, main


@pytest.fixture
def exports(tmp_path):
    daily, flow, meta = [tmp_path / f"{key}.csv" for key in ("daily", "flow", "meta")]
    daily.write_text(
        "ts_code,trade_date,open,high,low,close,amount\n"
        "000001.SZ,20230105,21,21,21,21,500\n"
        "000001.SZ,20230103,18,21,18,20,250.5\n"
        "600000.SH,20230103,18,21,18,20,100\n"
    )
    flow.write_text("ts_code,trade_date," + ",".join(FLOWS) + "\n000001.SZ,20230103,2,1,0.1,0\n")
    meta.write_text(
        "ts_code,trade_date,industry,eligible,can_buy,can_sell,adj_factor,lot_size,is_halted\n"
        "000001.SZ,2023-01-05,A,1,1,1,1,100,0\n"
        "000001.SZ,2023-01-04,A,1,0,0,1,100,1\n"
        "000001.SZ,2023-01-03,A,1,1,1,1,100,0\n"
    )
    return daily, flow, meta


def test_convert_offline(exports, tmp_path):
    daily, flow, meta = exports
    target = tmp_path / "processed" / "panel.csv"
    main(
        ["--daily", str(daily), "--flow", str(flow), "--metadata", str(meta), "--out", str(target)]
    )
    panel = load_panel(target)
    assert panel.symbol.tolist() == ["000001.SZ"] * 3
    assert panel.amount.tolist() == [250500, 0, 500000]
    assert panel.loc[0, FLOWS].tolist() == [20000, 10000, 1000, 0]
    assert panel.loc[1:, FLOWS].isna().all().all()
    assert panel.close.tolist() == [20, 20, 21]


def test_missing_and_duplicate_bars_are_not_silently_filled(exports):
    daily, _, _ = exports
    bars = pd.read_csv(daily)
    bars.iloc[1:].to_csv(daily, index=False)
    with pytest.raises(ValueError, match="Missing daily"):
        convert(*exports)
    pd.concat([bars, bars]).to_csv(daily, index=False)
    with pytest.raises(pd.errors.MergeError):
        convert(*exports)


def test_do_not_fill_a_halt_from_the_future(exports):
    _, _, meta = exports
    pd.read_csv(meta).iloc[:2].to_csv(meta, index=False)
    with pytest.raises(ValueError, match="previous close"):
        convert(*exports)
