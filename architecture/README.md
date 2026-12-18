# 系统架构 · 从一份行情到一笔成交

[项目首页](../README.md) · [模块速查](#各模块负责什么) · [运行示例](../README.md#快速开始)

假设周一收盘时模型选中了股票甲，周二开盘却买不到。要解释这个结果，先分清三份数据。**分数**说明甲排第几，**目标**说明想持有多少，**成交记录**才说明实际买到了多少。它们由不同模块生成，可以分别核查。

## 数据怎样流动

箭头表示数据交给谁。上半段决定买什么，下半段分别回答“历史上会怎样”和“现在有什么建议”。图中各分支按任务选择。

```mermaid
flowchart TD
    D["行情、成分、财报"] --> F["因子 · 同一天比较多个标的"]
    D --> S["策略 · 逐个标的判断方向"]
    F --> L["线性打分"]
    F --> M["模型打分"]
    L --> T["排名和目标名单"]
    M --> T
    T --> B["股票组合回测"]
    T --> P["股票每日信号"]
    S --> A["单标的回测"]
    S --> U["期货组合回测"]
    S --> Q["每日方向记录"]
    Q --> H["期货组合工具 · 风控和手数"]
    B --> N["历史净值与费用"]
    A --> Q1["期末资金与交易统计"]
    U --> N
    P --> R["供复核的建议清单"]
    H --> R
```

配置决定使用哪些数据、因子、策略和风险规则。回测自行维护模拟持仓，日常工具根据调用方提供的行情、持仓或资金计算建议。生成一份建议不会改变回测账户。

## 模块如何调用

箭头从调用方指向它使用的模块。图中合并了同一包内的函数，保留主要的跨模块调用。虚线表示只复用一部分函数。

```mermaid
flowchart LR
    E["命令行与工具"] --> C["config"]
    E --> B["backtest"]
    E --> G["signals"]
    E --> R["risk"]
    E --> P["portfolio"]
    B --> D["data"]
    B --> F["factors"]
    B --> S["strategies"]
    B --> R
    B --> P
    G --> D
    G --> F
    G --> S
    G --> R
    G --> P
    G -.->|"可交易性、相对权重、集成模型"| B
    D --> C
```

例如 [每日组合](../jq_framework/signals/daily_portfolio.py) 从回测包导入 `is_tradeable` 和 `vol_relative_weights`。它可以复用交易限制和权重算法，无需启动历史回测。修改这些函数时，两条路径都要验证。

## 各模块负责什么

| 设计页 | 对外提供什么 | 在哪里找实现 |
|---|---|---|
| [配置](data.md#配置如何生效) | 确定实际读取的文件，把 YAML 解析为字典 | [config](../jq_framework/config/) |
| [数据](data.md#一份日线怎样进入缓存) | 按代码和日期提供行情、历史成分及可用的财务记录 | [data](../jq_framework/data/fetchers/) |
| [因子](scoring.md#因子如何计算) | 从单个指标得到一组可排序的分数 | [factors](../jq_framework/factors/) |
| [策略](scoring.md#策略如何表达交易意图) | 从一段行情得到方向和目标仓位 | [strategies](../jq_framework/strategies/) |
| [模型与每日信号](signals.md) | 训练、保存和加载模型，生成目标与持仓诊断 | [signals](../jq_framework/signals/) 和 [训练器](../jq_framework/backtest/walk_forward.py) |
| [风险控制](risk.md#股票如何判断退出) | 判断退出、缩减敞口、限制保证金 | [risk](../jq_framework/risk/) |
| [组合与手数](risk.md#期货如何换算成手数) | 把期货权重换算成整手与保证金 | [portfolio](../jq_framework/portfolio/) |
| [回测与绩效](backtest.md) | 依时间推进持仓、费用、净值与基准 | [backtest](../jq_framework/backtest/) |
| [离线示例](../jq_framework/examples/run_demo.py) | 生成合成行情，分别演示因子排名和策略信号 | [examples](../jq_framework/examples/) |

股票的持仓更新在回测包中。期货的整手计算在组合包中。要追踪一只股票为何没有成交，从 [开盘执行](backtest.md#股票怎样从目标变成持仓) 开始。

## 选择阅读路线

- **第一次阅读**　先运行 `python -m jq_framework.examples.run_demo`。对照[因子与策略](scoring.md)理解两类输出。这个示例只计算信号，尚未模拟成交。
- **核对历史结果**　先确认[数据日期和版本](data.md)，再查[训练与预测](signals.md)、[执行和费用](backtest.md)。
- **新增模块或接口**　先找到上表中的输入、返回值和调用方，再按[扩展示例](../README.md#扩展接口)实现。调整关键代码时执行[文档同步检查](../skills/jq-workflow/SKILL.md#关键代码与文档同步)。
