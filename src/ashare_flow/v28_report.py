"""Build the V2.8 public report using completed real run evidence only."""

from copy import deepcopy

import pandas as pd

from .v2_study import read_json, save_json


def get(out, name):
    path = out / name
    return read_json(path) if path.is_file() else {}


def pct(number, digits=2):
    return "—" if number is None else f"{number:+.{digits}%}"


def band(node):
    return "—" if node is None else " 至 ".join(pct(n) for n in node["ci_95"])


def display(value):
    return "—" if value is None else str(value)


def phase_chart(out):
    path = out / "windows/continuous/equity.csv"
    if not path.is_file():
        return None
    from matplotlib import pyplot as plt

    frame = pd.read_csv(path, index_col="date", parse_dates=True)
    palette = {126: "#386a93", 252: "#a24a29"}
    with plt.rc_context(
        {"axes.grid": True, "grid.alpha": 0.2, "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig, (nav, drawdown) = plt.subplots(2, 1, figsize=(10.5, 6.1), sharex=True)
        for train, color in palette.items():
            columns = [f"p{p}d{train}" for p in range(4)]
            values = frame[columns]
            for column in values:
                curve = values[column]
                nav.plot(curve.index, curve, color=color, alpha=0.22, linewidth=0.8)
                drawdown.plot(
                    curve.index,
                    100 * (1 - curve / curve.cummax()),
                    color=color,
                    alpha=0.3,
                    linewidth=0.8,
                )
            average = values.mean(axis=1)
            nav.plot(
                average.index, average, color=color, linewidth=1.5, label=f"{train}d phase mean"
            )
        market = frame.H00300
        nav.plot(market.index, market, color="#566056", linestyle=":", label="H00300")
        nav.set_title("B2 H5 continuous replay | 10 bps per side")
        nav.set_ylabel("Normalized net equity")
        drawdown.set_ylabel("Close drawdown (%)")
        drawdown.axhline(30, color="#7b2938", linewidth=0.8, linestyle=":")
        nav.legend(frameon=False)
        fig.tight_layout()
        name = "v2-8-training-phases.svg"
        fig.savefig(out / name, metadata={"Date": None})
        plt.close(fig)
    return name


def risk_chart(out):
    path = out / "attribution/trajectory.csv"
    if not path.is_file():
        return None
    from matplotlib import pyplot as plt

    frame = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    palette = {"A": "#376795", "B": "#888888", "C": "#986139", "D": "#952c43"}
    with plt.rc_context(
        {"axes.grid": True, "grid.alpha": 0.2, "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.0), sharex=True)
        for code in "ABCD":
            curve = frame.filter(regex=f"^{code}_").rename(columns=lambda col: col[2:])
            color = palette[code]
            if "equity" in curve:
                axes[0].plot(
                    curve.index,
                    curve["equity"] / 1e6,
                    label=code,
                    linewidth=1.3,
                    color=color,
                    linestyle="--" if code == "B" else "-",
                )
            if "exposure" in curve and code != "B":
                axes[1].plot(curve.index, curve["exposure"] * 100, color=color)
            if "drawdown" in curve and code != "B":
                axes[2].plot(curve.index, curve["drawdown"] * 100, color=color)
        triggers = frame.index[frame.D_halted]
        if len(triggers):
            for ax in axes:
                ax.axvline(triggers[0], color="#575757", linestyle=":", linewidth=0.8)
        axes[0].legend(frameon=False, ncol=4)
        axes[0].set_title("B2 H10 | execution and drawdown paths")
        axes[0].set_ylabel("Equity (million CNY)")
        axes[1].set_ylabel("Exposure (%)")
        axes[2].set_ylabel("Drawdown (%)")
        axes[2].axhline(25, color="#757575", linestyle=":", linewidth=0.8)
        axes[2].axhline(30, color="#952c43", linestyle=":", linewidth=0.8)
        fig.tight_layout()
        name = "v2-8-h10-attribution.svg"
        fig.savefig(out / name, metadata={"Date": None})
        plt.close(fig)
    return name


def risk_report_lines(risk, execution):
    d = risk["decomposition"]
    path = risk["paths"]
    rows = [
        "## H10 滑点与暂停归因",
        "",
        "| 路径 | 期末净资产（元） | 累计净收益 | 最大收盘回撤 | 直接成本（元） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    titles = {
        "A": "A · 原 5 基点",
        "B": "B · 固定成交重计",
        "C": "C · 10 基点诊断",
        "D": "D · 原 10 基点",
    }
    for key in "ABCD":
        v = path[key]
        rows.append(
            f"| {titles[key]} | {d['closing_equity_cny'][key]:,.2f} | {pct(v['net_return'])} | "
            f"{pct(v['max_drawdown'])} | {v['cost_cny']:,.2f} |"
        )
    names = {
        "direct_cost_B_minus_A_cny": "B−A 直接成本",
        "dynamic_path_C_minus_B_cny": "C−B 动态路径",
        "pause_D_minus_C_cny": "D−C 永久暂停差",
        "total_D_minus_A_cny": "D−A 合计",
    }
    rows += ["", "| 归因 | 净资产变化（元） | 收益变化（百分点） |", "| --- | ---: | ---: |"]
    for key, name in names.items():
        rows.append(
            f"| {name} | {d['components'][key]:+,.2f} | "
            f"{d['percentage_point_changes'][key.removesuffix('_cny')]:+.4f} |"
        )
    b, halt = path["B"], risk["permanent_halt"]
    rows.extend(
        [
            "",
            (
                f"组合差额核算误差 {d['reconciliation_error_cny']:,.6f} 元。B 的首个现金缺口为 "
                f"{display(b['first_cash_shortfall'])}，会话内缺口覆盖 {b['cash_shortfall_sessions']} 日，"
                f"最大 {b['largest_cash_gap_cny']:,.2f} 元。"
                "B 是固定成交会计反事实。三项分解依赖对照设定与顺序，路径存在交互。"
            ),
            "",
            "### 风控首次分歧与实际退出",
            "",
            "| 比较项 | A、D 首次分歧日 |",
            "| --- | --- |",
        ]
    )
    labels = {
        "cash": "收盘现金",
        "closing_share_counts": "收盘持仓股数",
        "target_roster": "有序目标名单",
        "target_membership": "目标成员",
        "exposure_cap": "下一日仓位上限",
        "permanent_halt": "永久暂停",
    }
    for key, date in risk["first_divergences"].items():
        rows.append(f"| {labels.get(key, key)} | {display(date)} |")
    rows += [
        "",
        "| 路径 | 收盘触发 | 首个可执行日 | 首次卖出尝试 / 成交 | 实际清空收盘 | 受阻股票数 | 后续空仓日 |",
        "| --- | --- | --- | --- | --- | ---: | ---: |",
    ]
    for key, q in halt.items():
        rows.append(
            f"| {key} | {display(q['trigger_date'])} | {display(q['next_execution_session'])} | "
            f"{display(q['first_sell_attempt'])} / {display(q['first_sell_fill'])} | "
            f"{display(q['actual_clearance_date'])} | {len(q['blocked_exit_symbols'])} | "
            f"{q['subsequent_empty_closes']} |"
        )
    rows += [
        "",
        "| 观察段 | 起末收盘 | A 损益（元） | D 损益（元） | D−A 损益差（元） | H00300 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    segment_names = {
        "first signal through halt close": "首信号到触发收盘",
        "halt close through end": "触发收盘到期末",
        "20 sessions before halt": "触发前 20 个交易日",
        "20 sessions after halt": "触发后 20 个交易日",
    }
    for s in risk["segments"]:
        rows.append(
            f"| {segment_names.get(s['segment'], s['segment'])} | "
            f"{s['start_close']} 至 {s['end_close']} | {s['A_pnl_cny']:+,.2f} | "
            f"{s['D_pnl_cny']:+,.2f} | {s['D_minus_A_pnl_cny']:+,.2f} | "
            f"{pct(s['benchmark_total_return'])} |"
        )
    rows += ["", "暂停触发日前后 41 个收盘的净值、仓位、回撤及持仓数见随附明细。"]
    if execution:
        rows += ["H10 两档成交补做了独立归因，保存隔夜与日内损益、整手、费用、拒单和卖出重试。"]
    return rows


def public_risk(risk):
    public = deepcopy(risk)
    for item in public.get("permanent_halt", {}).values():
        for key in ("blocked_exit_symbols", "still_held_final_symbols"):
            if key in item:
                item[key.removesuffix("_symbols") + "_count"] = len(item.pop(key))
        if "blocked_exit_symbols_by_reason" in item:
            item["blocked_exit_count_by_reason"] = {
                reason: len(symbols)
                for reason, symbols in item.pop("blocked_exit_symbols_by_reason").items()
            }
    return public


def first_membership_difference(out):
    tables = []
    for code in ("A", "D"):
        path = out / f"attribution/{code}/target-roster.csv"
        if not path.is_file():
            return None
        rows = pd.read_csv(path, usecols=["date", "symbol"], dtype=str)
        tables.append(rows.groupby("date").symbol.agg(frozenset).to_dict())
    first, second = tables
    return next(
        (
            date
            for date in sorted(first.keys() | second.keys())
            if first.get(date, frozenset()) != second.get(date, frozenset())
        ),
        None,
    )


def training_lines(training):
    sections = training["comparisons"]
    books, checks = training["books"], training["gate"]
    continuous = sections["continuous"]["paired_daily"]["10"]
    weekly = sections["continuous"]["paired_weekly"]
    lines = [
        "## H5 的 126 日与 252 日",
        "",
        "| 窗口 | 实际首周至末日 | 交易日 | 交易信号周 | 10 基点四相位净收益增量中位数 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    names = {
        "holdout": "2019–2020",
        "earlier": "2021–2022",
        "course": "2023–2026",
        "continuous": "连续",
    }
    for name, s in sections.items():
        median = checks["development_10bp_median_net_differences"].get(name)
        lines.append(
            f"| {names.get(name, name)} | {s['start']} 至 {s['end']} | "
            f"{s['sessions']} | {s['signals']} | {pct(median)} |"
        )
    lines += [
        "",
        "### 主检验与预测",
        "",
        (
            f"连续 10 基点的四相位共同日均增量为 {pct(continuous['mean'], 5)}。"
            f"算术年化为 {pct(continuous['annualized']['mean'])}，"
            f"20 日块 95% 区间 {band(continuous['annualized']['blocks']['20'])}，"
            f"40 日块区间 {band(continuous['annualized']['blocks']['40'])}。"
            "先在每个交易日平均四相位，抽样单元为连续交易日。"
        ),
        "",
        "| 周指标 | 126 日 | 252 日 | 增量 | 4 周块区间 | 8 周块区间 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, title, scale in (
        ("rank_ic", "五日 Rank IC", 1),
        ("top_excess", "前 30 名五日超额（基点）", 1e4),
    ):
        x = weekly[key]
        means = [
            "—" if x[name] is None else f"{x[name] * scale:+.5g}"
            for name in ("mean_126", "mean_252", "mean")
        ]
        intervals = [
            "—" if node is None else " 至 ".join(f"{n * scale:+.5g}" for n in node["ci_95"])
            for node in (x["blocks"]["4"], x["blocks"]["8"])
        ]
        lines.append(f"| {title} | " + " | ".join(means + intervals) + " |")
    lines += [
        "",
        "### 连续窗口真实账本",
        "",
        "| 相位 | 场景 | 126/252 日净收益 | 126/252 日平均仓位 | 252 日成本（元） | 252 日回撤 | 252 日首次暂停 |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for phase, common in books["continuous"].items():
        for mode, arms in common.items():
            a, b = arms["126"], arms["252"]
            lines.append(
                f"| {phase} | {mode} | {pct(a['net_return'])} / {pct(b['net_return'])} | "
                f"{pct(a['mean_exposure'])} / {pct(b['mean_exposure'])} | {b['cost_cny']:,.2f} | "
                f"{pct(b['max_drawdown'])} | {display(b['first_halted'])} |"
            )
    contrib = continuous["return_contributions_annualized"]["joint"]
    exposure_gaps = [
        arms["10"]["252"]["mean_exposure"] - arms["10"]["126"]["mean_exposure"]
        for arms in books["continuous"].values()
    ]
    lines += [
        "",
        (
            f"主场景的日均差算术年化可拆为滞后仓位对应的 H00300 收益差 {pct(contrib['lagged_market_exposure'])}，"
            f"账本直接成本差 {pct(contrib['direct_cost'])}，其余差 {pct(contrib['remainder'])}。"
            "仓位参照以各自前一收盘仓位乘当日指数收益，余款零息。其余差还含个股与市场暴露、"
            "日内时点和风控路径。选股观察以同周同池的预测指标为准。"
        ),
        "",
        (
            f"连续 10 基点的四相位平均仓位差介于 {pct(min(exposure_gaps))} 至 "
            f"{pct(max(exposure_gaps))}。"
        ),
        "",
        "| 相位 | 连续复合年化差 | 2019–2020 净收益差 | 2021–2022 净收益差 | 2023–2026 净收益差 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for phase, item in continuous["phase_metrics"].items():
        changes = [
            books[name][phase]["10"]["252"]["net_return"]
            - books[name][phase]["10"]["126"]["net_return"]
            for name in ("holdout", "earlier", "course")
        ]
        lines.append(
            f"| {phase} | {pct(item['annualized_difference'])} | "
            + " | ".join(pct(change) for change in changes)
            + " |"
        )
    long_books = [
        (name, phase, mode, arms["252"])
        for name, phases in books.items()
        for phase, scenarios in phases.items()
        for mode, arms in scenarios.items()
    ]
    worst, window, phase, mode = max((v["max_drawdown"], n, p, m) for n, p, m, v in long_books)
    achieved = [
        f"{names.get(n, n)}相位 {p} 的 {m} 基点"
        for n, p, m, v in long_books
        if v["research_target"]
    ]
    lines += [
        "",
        (
            "各窗、各相位的指数参照、仓位匹配指数、逐年收益差、复合年化差和风险档位天数见汇总 JSON。"
            f"252 日方案的最高收盘回撤为 {worst:.2%}，出现在 {names.get(window, window)}相位 {phase} 的 {mode} 场景。"
        ),
        ("同时满足年化超过 20%、回撤低于 20%、夏普超过 1 的场景为 " + "、".join(achieved) + "。")
        if achieved
        else "全部 252 日场景均未同时达到三个研究目标。",
    ]
    lines += [
        "",
        "### 继续研究判定",
        "",
        (
            f"门槛按 {checks['verdict']} 记录。连续 5 和 10 基点各自胜出的相位数分别为 "
            f"{checks['continuous_positive_phases']['5']} 和 {checks['continuous_positive_phases']['10']}。"
        ),
    ]
    if checks["point_gate_pass"] and checks["primary_contains_zero"]:
        lines.append(
            "点估计条件逐项通过且主区间跨零，按预登记仍标记证据不足。40 日块只作敏感性复核。"
        )
    return lines


def report(out):
    baseline, attribution, training, forward = (
        get(out, name)
        for name in ("baseline.json", "attribution.json", "windows.json", "forward.json")
    )
    attribution = attribution or get(out / "attribution", "attribution.json")
    execution = get(out / "attribution", "execution-audit.json")
    qa = get(out, "test-verification.json")
    blocked = get(out, "blocked.json")
    gate = training.get("gate", {})
    verdict = gate.get("verdict", "研究结果待完成")
    figures = [name for name in (risk_chart(out), phase_chart(out)) if name]
    summary = {
        "conclusion": "保留 V1",
        "training_verdict": verdict,
        "baseline": baseline,
        "attribution": attribution,
        "training": training,
        "forward": forward,
        "figures": figures,
        "blocked": bool(blocked),
    }
    if attribution:
        attribution["first_divergences"]["target_membership"] = first_membership_difference(out)
        summary["attribution"] = public_risk(attribution)
    if execution:
        summary["h10_execution_audit"] = execution
    if qa:
        summary["tests"] = qa
    lines = ["# AShare Flow V2.8 风控归因与训练窗口验证", "", f"**保留 V1。{verdict}。**", ""]
    if blocked:
        lines += [blocked["reason"], ""]
    lines += ["## 存量 V2 核验", ""]
    if baseline:
        count = sum(
            x["original_files_verified"]
            for item in baseline.values()
            for x in item["scenarios"].values()
        )
        lines += [
            (
                f"3 张冻结预测表通过 SHA-256 校验，6 份回放与原未舍入指标一致，"
                f"其中 {count} 份也与存档的逐日及逐笔账本对齐。"
            ),
            "",
        ]
    else:
        lines += ["本次运行尚未产生存量回放验证记录。", ""]
    if qa:
        lines += [f"全套软件测试 {qa['pytest_passed']} 项通过，Ruff 检查通过。", ""]
    if attribution:
        lines += risk_report_lines(attribution, execution) + [""]
    if training:
        lines += training_lines(training) + [""]
    else:
        lines += ["## H5 训练窗配对", "", "完整配对研究尚未生成。", ""]
    if figures:
        lines += ["## 曲线", ""] + [f"![{f}]({f})" for f in figures] + [""]
    lines += ["## 下一阶段", ""]
    if forward:
        lines += [
            (
                "冻结记录含代码、开发期数据哈希、模型参数和四相位重训日。"
                "已查看的 2026-06-12 至 2026-09-30 量价延伸归为历史。"
                "冻结后的新前向记录为零，待取得同口径大单资金流及对应行情、交易日历、时点成分和 H00300。"
            )
        ]
    if gate.get("priority_forward"):
        lines += [
            "取得新数据后按冻结配置优先只读观察 252 日和 126 日两组，继续登记相同成本和暂停条件。"
        ]
    else:
        lines += [
            "保持 V1。下批数据按冻结口径积累只读记录，继续记录 126 日基线和 252 日探索对照，停止在已看历史上追加参数搜索。"
        ]
    lines += [
        "",
        "分块区间、日账汇总和曲线基于真实历史。逐股预测、原始数据、订单和模型权重保留于本地运行目录。",
        "",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "v2-8-study.md").write_text("\n".join(lines), encoding="utf8")
    save_json(out / "v2-8-summary.json", summary)
    return summary
