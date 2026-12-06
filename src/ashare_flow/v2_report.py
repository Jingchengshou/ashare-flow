"""Generate the Chinese research report and NAV charts from recorded real runs."""

import json
from pathlib import Path

import pandas as pd

from .v2_replay import save_csv

WINDOWS = ("holdout", "earlier", "course", "continuous", "reserve")
NAMES = {
    "holdout": "2019–2020",
    "earlier": "2021–2022",
    "course": "2023–2026",
    "continuous": "连续回放",
    "reserve": "2016–2018 历史复核",
    "later": "2026 B1 延伸",
}
STATES = {
    "PASS": "真实研究通过",
    "BLOCKED": "数据或前序条件不足",
    "FAILED": "失败",
    "SKIPPED": "跳过",
    "NOT_RUN": "未运行",
}


def read_optional(out, file):
    path = out / file
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def publishable(value):
    """Strip fields that may contain local paths or symbol-level information."""
    if isinstance(value, dict):
        return {
            key: publishable(item)
            for key, item in value.items()
            if key
            not in {
                "error",
                "terminal_symbols",
                "blocked_symbols",
                "suspended_symbols",
                "blocked_marks_cny",
                "holdings_at_first_touch",
            }
        }
    if isinstance(value, list):
        return [publishable(item) for item in value]
    return value


def _plot(out, table, kind):
    try:
        from matplotlib import pyplot as plt
    except ImportError:
        return False

    scenarios = ["B2-H5", "B2-H10", "B2-H20", "B2-FUSION", "H00300"]
    names = [key for key in scenarios if key in table and table[key].notna().any()]
    if not names:
        names = list(table.columns)
    style = {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "svg.hashsalt": "ashare-flow-v2",
    }
    with plt.rc_context(style):
        fig, (upper, lower) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        for name in names:
            equity = table[name].dropna()
            upper.plot(equity.index, equity, label=name, linewidth=1.25)
            lower.plot(equity.index, 100 * (1 - equity / equity.cummax()), linewidth=1.15)
        upper.set_title(f"AShare Flow V2 | {kind} | 5 bps")
        upper.set_ylabel("Net asset value")
        lower.set_ylabel("Close drawdown (%)")
        lower.axhline(30, color="#9b3c45", linestyle=":", linewidth=1)
        upper.legend(ncol=3, fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"v2-{kind}-equity.svg", metadata={"Date": None})
        plt.close(fig)
    return True


def charts(out, development, locked):
    figures = []
    for name in WINDOWS:
        section = locked if name == "reserve" else development.get("windows", {}).get(name, {})
        root = out / "reserve" if name == "reserve" else out / "development" / name
        curves = {}
        for model, result in section.get("models", {}).items():
            file = root / model / "equity.csv"
            if result["status"] == "PASS" and file.is_file():
                nav = pd.read_csv(file, index_col="date", parse_dates=True)
                curves[model] = nav["5"]
                if "H00300" in nav:
                    curves["H00300"] = nav["H00300"]
        if curves:
            table = pd.DataFrame(curves).sort_index()
            save_csv(table, out / f"v2-{name}-equity.csv", index=True)
            if _plot(out, table, name):
                figures.append(f"v2-{name}-equity.svg")
    return figures


def write_report(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    preflight = read_optional(out, "preflight.json")
    dev = read_optional(out, "development.json")
    locked = read_optional(out, "locked-test.json")
    frozen = read_optional(out, "freeze.json")
    figures = charts(out, dev, locked)
    selected = frozen.get("candidate")
    if locked.get("status") != "PASS":
        verdict = "数据不足"
    elif selected and locked.get("reserve_gate", {}).get("eligible_for_observation"):
        verdict = "V2 进入模拟观察"
    else:
        verdict = "保留 V1"
    data = {
        name: {
            key: detail[key]
            for key in (
                "status",
                "digest",
                "calendar",
                "missing_dates",
                "file_count",
                "coverage",
            )
            if key in detail
        }
        for name, detail in preflight.get("inputs", {}).items()
    }
    summary = publishable(
        {
            "conclusion": verdict,
            "inputs": data,
            "environment": preflight.get("source", {}),
            "development": dev,
            "locked_test": locked,
            "freeze": frozen,
            "figures": figures,
            "forward_validation": "待前向验证",
        }
    )
    record = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    (out / "v2-summary.json").write_text(record, encoding="utf8")
    lines = [
        "# AShare Flow V2 实验报告",
        "",
        f"**{verdict}。**",
        "",
        "后续同口径前向验证状态为待前向验证。",
        "",
        "## 数据与阶段",
        "",
        "| 数据 | 预检状态 |",
        "| --- | --- |",
    ]
    for name, item in data.items():
        lines.append(f"| {name} | {item.get('status', 'NOT_RUN')} |")
    lines.extend(["", "| 窗口 | V1 复现 | V2 开发 |", "| --- | --- | --- |"])
    for name, title in NAMES.items():
        a = dev.get("v1", {}).get(name, {}).get("status", "NOT_RUN")
        b = (locked if name == "reserve" else dev.get("windows", {}).get(name, {})).get(
            "status", "NOT_RUN"
        )
        lines.append(f"| {title} | {STATES.get(a, a)} | {STATES.get(b, b)} |")
    lines.extend(
        [
            "",
            "## 扣费净值与成本",
            "",
            "| 窗口 | 模型 | 单边滑点 | 净收益 | 回撤 | 费用和滑点（元） |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    entries = 0
    for name in WINDOWS:
        section = locked if name == "reserve" else dev.get("windows", {}).get(name, {})
        for model, item in section.get("models", {}).items():
            for bps, stat in item.get("metrics", {}).items():
                label = "额外延迟一日" if bps == "delay" else bps + " 基点"
                lines.append(
                    f"| {NAMES[name]} | {model} | {label} | {percent(stat['net_return'])} | "
                    f"{percent(stat['max_drawdown'])} | {stat['cost_cny']:.2f} |"
                )
                entries += 1
    if not entries:
        lines = lines[:-2] + ["本轮尚无可发布的 V2 真实回测收益、回撤、交易成本或压力结果。"]
    lines.extend(["", "## 基线与配对区间", ""])
    for name, item in dev.get("v1", {}).items():
        for arm, result in item.get("arms", {}).items():
            bps5, bps10 = result["metrics"]["5"], result["metrics"]["10"]
            lines.append(
                f"- {NAMES[name]} V1 {arm}，5 / 10 基点净收益 "
                f"{percent(bps5['net_return'])} / {percent(bps10['net_return'])}，"
                f"回撤 {percent(bps5['max_drawdown'])} / {percent(bps10['max_drawdown'])}。"
                f"核验状态 {STATES[result['status']]}。"
            )
    if entries:
        lines.append("配对的日收益与周预测分块区间、成交压力判据和状态分类指标见 v2-summary.json。")
    else:
        lines.append("缺少配对实证观测，未产生置信区间。")
    if figures:
        lines.extend(["", "## 净值与回撤", ""])
        lines.extend(f"![{file}]({file})" for file in figures)
    lines.extend(
        [
            "",
            "## 运行记录",
            "",
            f"成功完成的模型与开发窗口组合共 {dev.get('successful_model_window_runs', 0)} 个。",
            "数据清单、哈希、各模型判据、分组结果与压力结果见随附 JSON。",
            "演示和单元测试的模拟数据仅用于软件验证。",
        ]
    )
    (out / "v2-study.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return summary
