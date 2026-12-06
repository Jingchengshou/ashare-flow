# AShare Flow · A 股资金行为研究

一个离线研究项目。它用同一股票池、训练窗口和执行规则，同时跑两组 LightGBM，检验大额主动买卖信息能否改善未来五个交易日的相对收益排序。

| 实验 | 特征 | 需要回答的问题 |
| --- | --- | --- |
| `price` | 6 个量价指标 | 仅靠量价能得到怎样的排序和净值？ |
| `price_flow` | 量价加 5 个资金指标 | 资金行为对 Rank IC、扣费收益和回撤有多少增量？ |

**当前阶段为研究原型。** 内置数据完全虚构。未接入券商、实盘委托、在线数据服务或账户密钥。大额主动买卖只反映成交压力，无法据此确认交易者身份。

## 第十一至十四阶段 · 行业限仓、隔周调仓与预测期限

[实验方案和停止条件](docs/portfolio-protocol.md) · [四轮研究报告](docs/portfolio-study.md) · [完整指标](docs/portfolio-study.json)

冻结第十轮原模型分数，回放 131 份账本。行业限制、预算再分配和两个隔周调仓起点均未持续超过原规则。量价加资金模型在 2021–2022 年窗口的五日与十日平均超额均为负，零成本回放仍亏损 16.85%。保留原规则，暂停在旧预测上调参。补齐的 2016–2018 年样本只做了数据核验。

![三个时期的预测超额与区间](docs/portfolio-study.svg)

## 第十阶段 · 行业轮动与资金共振

[实验方案](docs/sector-protocol.md) · [跨时期对照与收益分解](docs/sector-study.md) · [全部指标](docs/sector-study.json)

单独测试行业强度、板块资金、个股共振，再联合加入全部九个字段。量价加资金 B2 的联合方案在新增的 2019–2020 年历史窗口把累计净收益由 11.56% 提至 19.53%，但在 2023–2026 年原区间由 60.34% 降至 30.42%。原区间前 30 名的最大行业平均占比由 27.33% 升至 34.63%。四组都未通过跨时期筛选，保留原模型。

![三个窗口相对原模型的累计净收益差](docs/sector-study.svg)

## 第九阶段 · 下行风险与新仓过滤

[实验方案](docs/downside-protocol.md) · [等量选股与交易对照](docs/downside-study.md) · [全部指标](docs/downside-study.json)

冻结原收益预测，单独识别未来五日收益后 10% 的股票。原区间量价加资金 B2 中，过滤高风险新仓后，最大回撤由 16.04% 降至 13.01%，累计净收益由 60.34% 降至 50.62%。按相同新仓名额、直接用原收益排序的对照组获得 55.91%。三种风险规则均未通过跨窗口筛选，保留原模型。

![原模型、新仓风险过滤和名额对照的历史累计收益](docs/downside-study.svg)

## 第八阶段 · 改变学习目标

[实验方案](docs/objective-protocol.md) · [预测与交易对照](docs/objective-study.md) · [全部指标](docs/objective-study.json)

固定第四轮特征、持仓缓冲和风控，比较原回归、前 10% 分类、LambdaRank、加权回归与等权排名融合。原区间 B2 中，LambdaRank 每周预测前 30 名里，进入未来收益前 10% 的比例从 11.94% 提高至 16.10%，落入后 10% 的比例也从 11.42% 升至 17.59%。五日平均超额从 30.65 降到 18.10 个基点。四个新方案均未通过跨窗口筛选，保留原回归模型。

![不同训练目标下的领涨和落后股票占比、平均仓位与累计净收益](docs/objective-study.svg)

## 第七阶段 · 个股因子独立检验

[实验方案](docs/factor-protocol.md) · [预测与交易对照](docs/factor-study.md) · [全部指标](docs/factor-study.json)

分别给第四轮模型增加资金持续性、相对强度、量价结构或风险质量，每次只加一组。没有一组通过两个 B2 窗口的联合筛选。原区间风险质量组的全池 Rank IC 从 0.0393 提高到 0.0458，但前 30 名跑赢比例从 51.42% 降至 50.19%，累计净收益从 60.34% 降至 23.28%。保留原特征和默认交易行为。

![全池排序和前 30 名的预测表现](docs/factor-study.svg)

## 第六阶段 · 周频选股与日频加仓

[实验方案](docs/restore-protocol.md) · [加仓损益与复现步骤](docs/restore-study.md) · [汇总指标](docs/restore-study.json)

冻结选股名单，在市场回暖后只补已有仓位。原区间资金流 B2 的累计净收益从第五轮的 21.48% 提高到 29.01%，加入快速反弹条件后达到 30.61%。但单独取消 2024 年 9 月 20 日至 27 日这一周的快速反弹补仓，重跑后仅剩 21.86%。保留第四轮原规则作为对照，未改变默认模拟行为。

![快速反弹补仓的七个周期及其收益集中度](docs/restore-study.svg)

## 第五阶段 · 市场状态与动态仓位

[实验方案](docs/regime-protocol.md) · [回测与复现步骤](docs/regime-study.md) · [汇总指标](docs/regime-study.json)

冻结第四轮的量价 B1 和量价加资金 B2，比较原规则、五档动态上限、固定 60% 上限及滞后一天的动态信号。资金流 B2 在 2021–2022 年的回撤从 22.57% 缩至 13.12%，在原区间的累计净收益却从 60.34% 降至 21.48%。保留原规则，暂不默认启用动态仓位。

![资金流 B2 两段回测与加仓延迟](docs/regime-study.svg)

## 第四阶段 · 六种换仓规则与跨时段复核

[实验方案](docs/policy-protocol.md) · [三段回测与复现步骤](docs/policy-study.md) · [汇总指标](docs/policy-study.json)

成本门槛 B5 在五组对照中都降低了单边换手，只有在较早窗口减少了亏损。原区间表现最好的量价加资金 B2 年化收益 19.46%，最大回撤 16.04%，夏普 1.050。较早窗口该组合亏损 17.75%，后续 76 个交易日缺乏同口径资金数据。量价 B1 继续作为研究基线，B2 留待进一步验证。默认模拟规则不变。

![不同窗口的换手降幅与净收益差](docs/policy-study.svg)

## 第三阶段 · 30/45 持仓缓冲

[前后对照与复现步骤](docs/buffer-study.md) · [汇总指标](docs/buffer-study.json)

沿用首轮 142 期预测，新开仓限前 30 名，前 45 名的已有持仓优先保留。量价组换手减少 18.31%，累计扣费收益从 38.04% 升至 53.70%。量价与资金组换手减少 22.22%，累计扣费收益从 35.97% 升至 40.86%，最大回撤也从 13.78% 升至 17.05%。后续检验见第四阶段。

![同一批预测下持仓缓冲的影响](docs/buffer-study.svg)

## 首次历史回测

[完整报告、曲线与复现方法](docs/first-study.md) · [汇总数据](docs/first-study.json)

2023-09-01 至 2026-06-12，沪深 300 历史主板样本中，量价策略累计净收益 38.04%、最大回撤 16.26%。加入资金因子后，累计净收益 35.97%、最大回撤 13.78%。同期沪深 300 全收益指数上涨 34.87%。单边滑点由 5 个基点升至 10 个基点后，两组均落后于指数。该结果仅为历史研究，不能视为预期收益。

![首轮历史回测曲线](docs/first-study.svg)

## 五分钟跑通

建议使用 Python 3.12，在解压后的项目根目录执行。先创建虚拟环境。

```bash
python -m venv .venv
```

Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1` 激活。macOS 或 Linux 用 `source .venv/bin/activate` 激活。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
ashare-flow --demo --config configs/research.toml --out runs/demo
```

每次选择新的输出目录。模拟集包含 48 只虚构股票、500 个工作日、一次停牌和一次封涨停示例，日期并未使用真实交易所日历。模拟资金流只与当日价格及噪声有关。它适用于排查代码问题，不能检验真实收益。

## V2 滚动重训研究

[预登记协议](docs/v2-protocol.md) · [实验报告](docs/v2-study.md) · [进度](docs/v2-progress.md)

在独立研究分支运行。先按协议和附带数据工具准备固定版的 `data/course`、`data/earlier`、`data/holdout`、`data/cn_data.zip`、`data/H00300.csv`。锁参验证另需 `data/reserve`。可用 `--help` 查看路径覆盖选项。可选算法和画图依赖通过 `python -m pip install -e ".[dev,v2]"` 安装。

可用下列命令恢复已登记的免费学术数据。Git blob 与 SHA-256 通过后才将文件登记为就绪。网络恢复后重执行同一个命令可续下。

```bash
python -m ashare_flow.v2_data --only course --workers 20
python -m ashare_flow.v2_data --only qlib
python -m ashare_flow.v2_data --only benchmark
```

保留历史的原文件可提前暂存并核验字节哈希。运行 `--stage freeze` 生成冻结记录后，可用 `python -m ashare_flow.v2_data --only benchmark --windows reserve` 纳入该期 H00300，再运行锁定检验。Windows 临时路径较长时，可给 pytest 传入工作区内的短路径，例如 `--basetemp ../pt-v2`。

```bash
python -m ashare_flow.v2_study --config configs/v2.toml --stage preflight --out runs/v2
python -m ashare_flow.v2_study --config configs/v2.toml --stage development --out runs/v2 --resume
python -m ashare_flow.v2_study --config configs/v2.toml --stage freeze --out runs/v2 --resume
python -m ashare_flow.v2_study --config configs/v2.toml --stage locked-test --out runs/v2 --resume
python -m ashare_flow.v2_study --config configs/v2.toml --stage report --out runs/v2 --resume
```

`--stage all` 顺序运行四个环节。检查点绑定输入内容、代码与协议版本、参数及依赖。数据变化后使用新输出目录，保留原记录。报告仅消费当前运行目录中已有的真实结果。开发初期和部分来源缺失时，状态记录会列出受影响的实验。运行目录中的逐股信号、日账、委托与权重应留在本地。

生成冻结回放后，可运行 `python scripts/audit_v2_execution.py --run runs/v2` 独立复算累计隔夜与日内损益、整手成交、资金和仓位受限、卖出重试和费用。


## V2.8 风控归因与训练窗口

[预登记方案](docs/v2-8-protocol.md) · [实验报告](docs/v2-8-study.md) · [结果与检验](docs/v2-8-summary.json)

V2.8 用连续开发期三个固定历史档案和 V2 存量分数。保留期及已看过的量价延伸独立记载。H10 的替代风控只用于回放归因，主研究比较 H5 的 126 与 252 日训练窗。

```bash
python -m ashare_flow.v28_study --config configs/v2-8.toml --prior runs/v2-final --out runs/v2-8 --resume
python -m ashare_flow.v28_study --out runs/v2-8 --stage report
```

固定档案缺失时可按 V2 的课程、Qlib 和 H00300 命令恢复开发期输入。V2.8 可按原模型和日历重算缺失的三张 V2 分数表，并核对固定哈希。单阶段可用 `--stage verify`、`--stage attribution` 或 `--stage windows`，模型检查点支持续跑。以新的输出目录保存来源或代码变化后的实验。原始行情、资金流、预测、订单与模型权重留在本地运行目录。

## 从哪个文件开始读

| 文件 | 职责 |
| --- | --- |
| [configs/research.toml](configs/research.toml) | 模拟资金、选股数量、风险预算、费用、训练窗口 |
| [data.py](src/ashare_flow/data.py) | 生成模拟数据，校验行情、资金和可交易标记 |
| [tushare_csv.py](src/ashare_flow/tushare_csv.py) | 合并本地 Tushare 导出表，统一金额单位 |
| [features.py](src/ashare_flow/features.py) | 构建量价和资金流向特征 |
| [model.py](src/ashare_flow/model.py) | 构造标签，滚动训练并输出截面预测 |
| [backtest.py](src/ashare_flow/backtest.py) | 按日记账、次日开盘模拟成交、回撤降仓 |
| [cli.py](src/ashare_flow/cli.py) | 运行对照实验并保存账单和汇总 |
| [tests](tests) | 检查交易时点、训练隔离、数据单位和风险规则 |

## 如何读实验结果

先读 `runs/demo/summary.json` 的 `source` 和 `config`，再读 `flow_minus_price`。其中每项按加入资金因子后的值减去量价基线计算。净收益和 Rank IC 越高越好，最大回撤按正数记录，差值为正表示风险增加。小数 0.01 对收益率表示一个百分点。

每组都有四张可追溯的表。

| 输出 | 查看内容 |
| --- | --- |
| `scores.csv` | 信号日、代码、预测分数、训练标签最晚实现日 |
| `daily.csv` | 每日权益、现金、实际仓位、回撤、下一日仓位上限与暂停状态 |
| `orders.csv` | 方向、请求股数、成交股数、含滑点价格、费用、受阻原因 |
| `ic.csv` | 已到期信号截面的 Spearman 秩相关系数 |

累计净收益按末日收盘权益计算，未假定期末全部清仓。年化口径为 252 个交易日，不满 252 个收益观测时不报年化收益。夏普比率假设无风险收益为零。单边换手为全期成交额除以两倍日均权益。费用字段不含已计入成交价格的滑点。

## 接入自己的数据

按 [数据约定](docs/data.md) 准备经过授权的 CSV，在本地运行。原始数据、实验结果与密钥均不应提交到 GitHub。

```bash
python -m ashare_flow.tushare_csv --daily data/daily.csv --flow data/moneyflow.csv --metadata data/metadata.csv --out data/panel.csv
ashare-flow --csv data/panel.csv --config configs/research.toml --out runs/real-01
```

已具备标准面板时直接运行第二行。更新参数后换一个输出目录，保留原实验供比较。

## 研究边界

默认 100 万元是可修改的模拟本金。默认 30% 是最大回撤容忍目标，25% 触发下一开盘尝试清仓并暂停，无法保证损失上限。详见 [研究协议和执行假设](docs/research.md)。

通用 CSV 接口要求完整的日期与股票面板。独立的历史研究入口支持本次样本内的上市时间差异、两例换股和全收益基准。持仓缓冲通过 `--hold-rank 45` 启用，默认沿用无缓冲的原规则。下一轮重点检验分红结算与跨时期稳定性。
