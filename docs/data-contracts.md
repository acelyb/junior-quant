# 数据接口 · 一个标的从日线到成交

假设要复核周一收盘选出的甲。先确认程序读到了哪一天的行情，再看当天的排名和目标，最后检查下一个交易日是否成交。以下以股票走步回测和每日组合为例。

```mermaid
flowchart LR
    A["按代码分组的日线"] --> B["每个因子一列"]
    B --> C["每只股票一个分数"]
    C --> D["目标名单"]
    H["旧持仓"] --> D
    D --> E["收盘建议与限制"]
    D --> F["回测待执行目标"]
    F --> G["次日开盘成交与持仓"]
```

## 1. 行情表如何传递

[每日组合](../jq_framework/signals/daily_portfolio.py)的 `price_dfs` 是字典。键是股票代码字符串，值是这只股票的 pandas DataFrame。代码保留前导零。每个交易日一行，日期升序，不能把不同股票的行拼成同一张单股表。

| 列 | 表示什么 | 输入前检查 |
|---|---|---|
| `date` | 行情所属交易日 | 转成日期时间，同一代码同一天只有一行 |
| `open`、`high`、`low`、`close` | 开、高、低、收价格 | 单位和复权基准一致。开盘成交需要有效开盘价 |
| `volume` | 成交量 | 核对数据源单位和停牌标记，不用前一天的量填补无成交日 |

传入 `as_of` 后，程序剔除晚于截止日的行情并移除空表。**截止日不保证每只股票当天都有报价。** 检查 `ref_prices` 中各自的日期。指数成分和财报的历史版本另查[可见时间](data.md#历史数据怎样保持可复验)。

## 2. 分数怎样交给选股器

| 接口 | 输入与返回值 | 常见误读 |
|---|---|---|
| [FactorBase.calc](../jq_framework/factors/base.py) | 单股截至当天的历史表 → 一个数或 `None` | 历史不足不能当成零涨幅 |
| `calc_cross_section` | 一组单股表 → 以代码为索引的 Series | 同一股票换了比较对象，截面值可能变化 |
| [composite_score_ml](../jq_framework/factors/composite_ml.py) | 行情、因子、模型和训练列序 → 按代码索引的分数 | 列数相同仍可能排错顺序。核对列名、转换和缺失处理 |
| [select_portfolio](../jq_framework/factors/composite.py) | 分数、数量上限、旧仓和缓冲名额 → 代码列表 | 列表可能优先保留旧仓，不能直接按列表顺序推断得分 |

例如分数从高到低是甲、乙、丙。持有乙和丙、目标两只、缓冲一名时，旧仓都能保留。若同一个函数没收到旧仓，结果就变成甲和乙。详见[筛选顺序](scoring.md#分数怎样变成名单)。

## 3. 每日组合返回哪些信息

`run_daily_portfolio` 返回字典。直接调用函数时，用 `prev_holdings` 传旧仓代码列表控制换手，用 `positions` 传各代码的 `entry_price` 和 `entry_date` 等信息供风控复核。命令行入口只传 `--positions-json` 时会从键推导旧仓列表。

- `score` 是按代码索引的分数。`target` 是名单。`new`、`kept`、`removed` 都相对于传入的旧仓。
- `weights` 和 `executable_weights` 按代码记录比例，`0.1` 表示 10%。后者只处理当时已知的部分限制。检查 `weight_status` 中哪些项目没有计算。
- `position_status` 给出持仓风险诊断。缺成本时可能出现 `cannot_compute`。`tradability` 反映已知行情，`next_open` 要到下次开盘才知道。
- 模型路径另有 `model_meta` 和 `stale_days`。核对模型训练末日、预测跨度和报价日期，见[加载校验](signals.md#模型怎样交给预测端)。

## 4. 从信号核对到账户

[走步引擎](../jq_framework/backtest/walk_forward.py)按窗口返回 `window_reports`。核对训练截止、测试区间和有效窗口，再看整个结果的 `n_windows`、`n_days` 和 `max_drawdown`。调用时指定新的 `persist_nav` 路径可保存逐日净值表，检查 `date`、`nav`、`bench_nav` 三列。

若目标一致而净值不同，按[换仓示例](backtest.md#用一笔换仓检查收益归属)分别核对开盘前后持仓、实际成交和费用。期货的输出单位是合约手数，另查[取整与保证金](risk.md#期货如何换算成手数)。
