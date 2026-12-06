# 数据约定

每个交易日、每个代码一行。输入为 UTF-8 CSV。时间按中国内地交易日，金额单位为元，价格为未复权人民币报价。必须使用当时已经公开的行业和股票池信息。用今日成分表回填整个历史会产生幸存者偏差。

| 标准字段 | 约定 |
| --- | --- |
| `date, symbol` | 例如 `2024-06-03,000001.SZ`，联合唯一 |
| `open, high, low, close` | 原始正价格，校验高低价区间 |
| `amount` | 当日成交额，单位元 |
| `buy_lg_amount, sell_lg_amount` | 大单主动买、卖金额，各为非负数 |
| `buy_elg_amount, sell_elg_amount` | 特大单主动买、卖金额，各为非负数 |
| `industry, eligible` | 当日行业、信号日收盘股票池资格 |
| `can_buy, can_sell` | 当天开盘能否执行相应方向，仅用于成交仿真 |
| `adj_factor` | 正的乘法复权因子，连续价格为原始价格乘该因子 |
| `lot_size` | 买入数量步长，正整数，示例用 100 |

布尔值接受 0、1、true、false。四个资金字段必须同时存在或同时留空。缺失保留为 NaN。停牌日必须保留记录，价格沿用上个收盘价，成交额为零，双向不可交易。无法确认能否在开盘成交时保守地标为不可成交，避免用全天成交量回推开盘成交能力。

## 离线转换

三表的连接键均为 `ts_code,trade_date`。支持日期 YYYYMMDD 和 YYYY-MM-DD。额外数据列被忽略。

| 源文件 | 键以外的必填列 | 换算 |
| --- | --- | --- |
| [daily](https://tushare.pro/document/2?doc_id=27) | open, high, low, close, amount | amount 千元乘 1,000 |
| [moneyflow](https://tushare.pro/document/2?doc_id=170) | buy_lg_amount, sell_lg_amount, buy_elg_amount, sell_elg_amount | 各字段万元乘 10,000 |
| 自备 metadata | industry, eligible, can_buy, can_sell, adj_factor, lot_size, is_halted | is_halted 为显式停牌标记 |

以 metadata 为准进行左连接，先于导入独立核对交易所日历和历史股票池。转换器只会为明确停牌的缺失行情沿用前收盘价。若首行停牌且无有效前收盘价，转换失败。不能把东方财富净额、Tushare 的 net_mf_amount 或盘后成交额直接当作上述四个字段。

## 当前限制

标准面板要求代码与日期的笛卡尔积完整。整日缺失无法仅凭输入检查。首版适用于所有标的均有可用报价历史的受控区间。没有实现上市前空值、退市清算或跨板块差异化最小申报规则。不要用未来价格填充历史空缺，也不要为满足格式而剔除退市股后宣称完成全市场回测。
