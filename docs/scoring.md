# 因子和策略 · 排名与方向怎么产生

[系统架构](README.md) · [模型与信号](signals.md) · [扩展示例](../README.md#扩展接口)

想问“今天哪只股票更强”，把多只股票放在一起比较，用因子。想问“这个标的现在该持有还是退出”，给策略一段历史行情，读取它的方向。两条路径都由调用方限制可见日期。

## 因子如何计算

[load_factor](../jq_framework/factors/composite.py) 按配置的 `module` 和 `class` 动态导入类，把 `params` 交给构造函数，再写入分组 `family` 和调仓层 `layer`。仅在磁盘上新增一个类不会自动启用它。

```mermaid
flowchart LR
    P["截至当日的行情"] --> B{"该股有预计算序列吗"}
    V["按需调用 calc_series"] --> B
    B -->|有| C["按该股行情末日取值"]
    B -->|无| D["调用 calc_value"]
    C --> F["汇集有效值"]
    D --> F
    F --> W["压低极端值的影响"]
    W --> I["按需消除行业均值差异"]
    V -->|计算报错| X["停止并检查输入"]
    D -->|计算报错| X
    I -->|求解失败| X
    I --> R["排名或标准化"]
```

[FactorBase](../jq_framework/factors/base.py) 把单股计算与同日比较分开。

- **单股计算**　通常只实现 `calc(df)`。需要代码和日期的指标可覆盖 `calc_value`。历史不足返回 `None`。空行情、`None` 和 `NaN` 跳过，零值参与排名。计算抛错时保留原异常。
- **预计算**　`calc_series` 一次产生按日期索引的序列，减少多个窗口重复计算。已有序列缺当天的值时不会自动重算。验证时任选一天，比较完整序列在该日的值与截断历史后单独计算的值。
- **同日比较**　`calc_cross_section` 按分位点截尾，将两端极值压到边界。有行业映射且启用中性化时，对有行业信息的股票拟合行业均值并取残差。最后选择排名或标准分。排名并列取平均名次，再把名次缩放到 0～1。三个不同值按升序可得到 0、0.5、1，全部相同时得到 0。

### 缺值和计算失败怎么区分

[走步回测](../jq_framework/backtest/walk_forward.py)与[单因子 IC](../jq_framework/factors/ic.py)共用 `build_series_cache`。没提供 `calc_series` 或它返回 `None` 时，按股票逐点计算。绑定[只读财报快照](data.md)的因子也必须逐点校验截止日和字段，不构建或读取预计算序列；缺少证据时停止排名。方法抛错时停止，先检查首个异常。行业信息不足时沿用原值，回归求解报错时停止。

单因子和组合 IC 都先过滤空行情，再从有效股票构建日期轴。非空行情缺少必需列会报错。

### 延迟取数用哪个股票池

组装因子时，框架用 `bind_factor_inputs` 将本次股票池写入因子的 `input_universe`，不修改配置或因子参数。

- IC 报告和回测优先使用调用时指定的股票池，未指定时使用 `multifactor.universe`。
- 训练和每日信号通过 `build_production_factors` 组装时，优先使用 `multifactor.ml_serving.universe`，未指定时使用 `multifactor.universe`。
- 走步回测和生产因子组装还会传入只读设置。自定义因子延迟加载数据时，要向取数接口传递 `read_only=self.read_only`。

## 多个因子怎样合成

| 路径 | 输入如何对齐 | 输出怎样产生 |
|---|---|---|
| [直接加权](../jq_framework/factors/composite.py) | 跳过空因子，按股票代码对齐，其余列缺值对加总贡献为零 | 每列乘权重后相加，缺列股票不会单独重新归一化 |
| [两层加权](../jq_framework/factors/composite.py) | 先按 `family` 分组，按配置降低相关指标的重复影响 | 先合成组内分数，再按组间预算合成。只有走这条分支才会调用 `_composite_twolevel` |
| [模型预测](../jq_framework/factors/composite_ml.py) | 取各列有效股票的并集，按代码排序。按训练列名填矩阵，缺值用当日该列均值，整列无值时填零并告警 | 按[派生特征规则](../jq_framework/factors/feature_engineering.py)重建需要的列，调用 `predict`。显式开启市值处理时再取残差 |

走步回测可以在训练期计算 [IC](../jq_framework/factors/ic.py)，即指标与随后收益的相关性。[权重策略](../jq_framework/backtest/direction.py)中，`static` 对有效项沿用配置权重，`ic` 按相关方向和稳定性分配权重，并限制幅度。每日线性打分默认使用配置权重，复核某个走步窗口时需提供当窗权重。

## 哪些股票参与比较

同一天可以有三份不同的代码集合。先核对股票在哪一步被排除，再排查因子公式。

| 集合 | 谁决定 | 影响 |
|---|---|---|
| 训练池 | [动态训练池](../jq_framework/factors/dynamic_pool.py)可按采样日的可见市值、成交额与上市时长筛选样本 | 改变模型从哪些股票上学习。额外训练股票不会因此自动进入当天的候选名单 |
| 选股池 | [范围扩展](../jq_framework/factors/universe_expansion.py)可把符合条件的非成员加入原有成分，新增门槛只作用于新增候选 | 改变参与截面排名的股票，也可能改变原有股票的相对位置 |
| 基准池 | 回测配置指定比较对象 | 提供衡量收益的参照。仅为计算基准而加载的股票不会因此参加选股 |

## 分数怎样变成名单

[select_portfolio](../jq_framework/factors/composite.py) 按分数降序排列。没有旧仓或缓冲为零时直接取前 N 名。传入旧仓和正缓冲 k 时，先按持仓顺序保留前 N + k 名内的旧仓，再从前 `max(N − k, 1)` 名引入新股，剩余空位按排名补齐，最终最多取 N 只。

例如选两只、缓冲一名。排名为甲、乙、丙，原来持有乙、丙。两只都在前三名内，结果仍是乙、丙。去掉旧仓输入，结果就变成甲、乙。这是两份分数相同而名单不同的常见原因。

走步归因启用时，[模型诊断](../jq_framework/factors/ml_diagnostics.py)读取分数、因子截面和选中名单，记录持仓暴露。随后[执行过滤](../jq_framework/backtest/intraday_filter.py)可按配置依次检查成交量、开盘强度和振幅，更新待执行名单。诊断保留过滤前的选股结果。核对次日实际成交还需查看[开盘记录](backtest.md#股票怎样从目标变成持仓)。

## 策略如何表达交易意图

[StrategyBase](../jq_framework/strategies/base.py) 合并默认参数和传入参数。`on_bar(bars)` 返回 `Signal`，由接收方解释方向。分窗或更换标的时，不要依赖另一个实例的历史变量。

| 接收方 | 怎样处理方向 |
|---|---|
| [单标的适配器](../jq_framework/strategies/adapter.py) | `next` 逐条累积历史，至少两条后调用策略。`hold` 不下单，`flat` 将目标设为零，`long` 做多，`short` 仅在 CTA 模式做空。目标比例限制在 0～0.98，完成的订单由 `notify_order` 记录 |
| [期货组合回测](../jq_framework/backtest/futures_walk_forward.py) | 在调仓时使用方向分。`long` 为正，`short` 为负，其他方向为零。组合另算权重，因此 `hold` 与这里的单标的语义有区别 |
| [每日策略](../jq_framework/signals/daily_runner.py) | 先按市场与允许列表筛选，再调用策略。输出逐标的记录供报告和组合工具使用 |

**扩展时验证**　先用[示例因子](../jq_framework/factors/examples/demo_factors.py)和[示例策略](../jq_framework/strategies/examples/demo_strategies.py)核对返回类型，再检查空数据、并列值、首个有效日和缺列。涉及模型时补查[后处理测试](../tests/test_ml_postprocess.py)，涉及方向时查[每日策略测试](../tests/futures/test_daily_runner.py)。
