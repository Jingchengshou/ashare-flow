import numpy as np
import pandas as pd
import pytest

from ashare_flow.data import FLOWS, load_panel, make_demo, validate_panel


def test_demo_and_csv_round_trip(tmp_path):
    panel = make_demo(15, 3)
    pd.testing.assert_frame_equal(panel, make_demo(15, 3))
    assert len(panel) == 45
    assert (~panel.can_buy & ~panel.can_sell).sum() == 1
    assert (~panel.can_buy & panel.can_sell).sum() == 1
    panel.loc[panel.symbol == "DEMO0000", "symbol"] = "000001"
    panel.loc[0, FLOWS] = np.nan
    path = tmp_path / "panel.csv"
    panel.iloc[::-1].to_csv(path, index=False)
    pd.testing.assert_frame_equal(panel, load_panel(path))


def test_csv_flags_and_invalid_rows():
    panel = make_demo(10, 4)
    panel["eligible"] = "0"
    panel["can_sell"] = panel.can_sell.astype(str)
    assert not validate_panel(panel).eligible.any()
    with pytest.raises(ValueError, match="Incomplete"):
        validate_panel(panel.iloc[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_panel(pd.concat([panel, panel.iloc[[0]]]))
    with pytest.raises(ValueError, match="halt"):
        validate_panel(panel.assign(can_buy=True))


@pytest.mark.parametrize(
    "column,value",
    [
        ("date", "bogus"),
        ("symbol", " "),
        ("can_buy", "nope"),
        ("lot_size", 1.5),
        ("buy_lg_amount", np.nan),
        ("amount", -1),
        ("low", 10000),
        ("adj_factor", 0),
        ("sell_elg_amount", np.inf),
    ],
)
def test_bad_field_raises(column, value):
    panel = make_demo(8, 3)
    panel[column] = panel[column].astype(object)
    panel.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_panel(panel)
