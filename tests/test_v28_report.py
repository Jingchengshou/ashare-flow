from ashare_flow.v28_report import first_membership_difference


def test_membership_comparison_ignores_order_and_detects_different_constituents(tmp_path):
    panels = {
        "A": "date,symbol,target_rank\n2020-04-10,A,1\n2020-04-10,B,2\n2020-04-17,A,1\n",
        "D": "date,symbol,target_rank\n2020-04-10,B,1\n2020-04-10,A,2\n2020-04-17,B,1\n",
    }
    for code, contents in panels.items():
        folder = tmp_path / "attribution" / code
        folder.mkdir(parents=True)
        (folder / "target-roster.csv").write_text(contents, encoding="utf8")
    assert first_membership_difference(tmp_path) == "2020-04-17"
