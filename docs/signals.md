# 模型与每日信号 · 怎样重用一次训练

启用[只读财报快照](data.md#如何固定财报版本)时，装配和模型加载均核对版本。迁移文件路径不改变版本，摘要或覆盖截止日变化需要使用匹配的模型。历史请求日必须可解析且在覆盖期内。

[系统架构](README.md) · [因子和策略](scoring.md) · [训练示例](../skills/jq-train-ml/SKILL.md) · [预测示例](../skills/jq-predict/SKILL.md)

回测要回答“当时能学到什么”，所以每个窗口重新拟合。每日预测要回答“用已有模型给今天的数据打几分”，所以加载已保存的模型。训练、保存和预测可以单独调用。

## 训练怎样切分数据

[走步引擎](../jq_framework/backtest/walk_forward.py) 中的常规 LightGBM 路径分四步。下面的日期都指数据日期。

1. `_build_train_xy` 每个采样日构造一组股票特征。每行对应一只股票的一天，标签是该股随后指定条数日线的收盘收益，公式为 `未来收盘价 / 当日收盘价 − 1`。停牌会推迟实际终点。数据截止时尚未到期的行不能参加拟合。
2. `_train_ml_model` 用末段采样日验证，按日期把同一天的股票分在一起。首次拟合还要排除标签终点晚于验证首日的早期行，防止提前看到后面的收益。
3. 有验证集时，各个随机种子独立观察误差，连续多轮没有改善就停止。验证选出的最佳轮数不超过一轮时剔除该成员。样本总数不足会停止训练。总量足够但切分后训练行不足时可改用全部样本定长训练。
4. 开启 `refit_full_sample` 后，按各自选定的轮数用完整已到期样本重新拟合。多成员预测取均值。后续独立测试期才能检验这个最终模型。

回测也支持岭回归，复用训练矩阵但更换拟合器。下面的文本文件存取针对 LightGBM。新增拟合器时，分别检查训练返回值、`predict` 接口和保存格式。

### 为什么按日期切分

假设周一的样本要用周五的收盘价计算标签。周三开盘前只能看到截至周二的数据，这条样本的特征虽然已经齐全，标签仍未知。随机拆分股票行还可能让同一天的部分股票进入训练集、另一部分进入验证集。按日期分组并核对标签终点，可以同时避开这两类问题。

验证时先检查训练与验证的日期范围，再看各成员的最佳轮数。验证集用于选择轮数，若开启全样本重拟合，这些日期随后也会进入最终训练。评估效果要使用更晚的独立日期。见[训练边界测试](../tests/test_ml_training_contract.py)。

## 模型怎样交给预测端

```mermaid
sequenceDiagram
    participant W as 训练调用方
    participant B as 走步训练器
    participant M as 模型存储
    participant P as 每日组合
    participant F as 评分器
    W->>B: 提供已截断行情和因子
    B-->>W: 模型、列名、训练诊断
    opt 调用方决定保存
        W->>M: 保存模型与元数据
        M-->>W: 返回版本目录
    end
    P->>M: 按预测跨度查找版本并校验
    alt 校验通过
        M-->>P: 返回模型、列名与元数据
        P->>F: 按训练列序构造预测矩阵
        F-->>P: 返回逐股分数
    else 无版本或不匹配
        M-->>P: 终止本次预测
    end
```

[模型存储](../jq_framework/signals/ml_model_store.py) 把训练结果和使用条件放在同一个目录。

- **写入**　`save_model_artifact` 先把 `meta.json` 和模型文件写入临时目录，再整体重命名。同一训练末日再次保存时追加时间后缀。单模型使用 `model.txt`，集成按元数据中的种子逐个保存。普通走步调用不会自动发布模型。
- **选择**　`latest_artifact_dir` 先过滤预测跨度，再按数据末日和目录名排序。`as_of` 能拦截训练末日晚于回放日的模型，不会自动回退。历史复验要将当时可用的版本单独放在一个根目录中。
- **校验**　`load_model_artifact` 对照因子规格、股票池和行业处理。提供行情日期时还会检查模型年龄、行情落后于模型的天数，以及行情距检查日的天数。后两项按日历日，模型年龄按行情日期并集计数。
- **历史质量**　[滚动检查](../jq_framework/signals/ic_redline.py)可用历史服务期间已到期的收益评估分数与实际排名的相关性。调用方决定是否执行检查和保存模型。加载器只处理已经存下来的版本。

## 每日输出如何解读

[run_daily_portfolio](../jq_framework/signals/daily_portfolio.py) 接收配置和可选旧仓。传入 `price_dfs` 可直接使用已有行情，否则按股票池取数。`as_of` 裁剪每只股票的日线，成分与财报的历史版本需另外确认。随后装配因子，按 `weighting` 选择模型或线性打分，最后选股并计算权重。

| 从结果中看什么 | 怎样解释 |
|---|---|
| `ref_prices`、`factor_data_diag` | 逐股报价日期与因子数据覆盖。只读模式可能在告警后继续，需查看降级原因 |
| `score`、`target`、`new / kept / removed` | 分数、目标名单以及相对传入旧仓的变化。未传旧仓时按新建仓计算 |
| `weights`、`executable_weights` | 建议比例及考虑已知阻买条件后的比例。次日开盘价和实际成交仍未知 |
| `position_status`、`tradability`、`weight_status` | 风险复核、交易限制及未计算项目。缺入场价时无法还原依赖成本的止损 |
| `model_meta`、`stale_days` | 模型分支的训练版本及其距最新行情的交易日数 |

另一条入口 [run_daily](../jq_framework/signals/daily_runner.py) 逐个策略调用 `on_bar`，返回记录列表。期货允许列表缺省时放行，显式空列表则不放行任何策略。股票的空列表表示不限制。组合工具还会按策略名称选取方向。

**验证入口**　[训练时间边界](../tests/test_ml_training_contract.py) · [同日多次保存](../tests/test_ml_model_store.py) · [预测日期](../tests/test_daily_portfolio_asof.py) · [持仓与权重](../tests/test_daily_portfolio_contract.py)

## 如何核对历史信号

还没有历史快照时，可先跑[股票模型端到端验收](code-quality.md#股票模型端到端验收)。它用合成行情训练并保存模型，再按信号日重放预测，检查次日委托、成交和账户净值。

想查某次调仓为什么和预测不同，先固定股票池、配置文件、行情快照和信号日。从仓库根目录运行[静态对账](../scripts/audit_signal_contract.py)或 [ML 对账](../scripts/audit_ml_signal_contract.py)。两者只读行情缓存，适用于单层股票组合。

省略 `--config` 时沿用[框架配置查找顺序](configuration.md)。下面以 ML 为例。将配置和快照路径换成已有文件和目录，确认快照包含成分股、日线和因子需要的输入。静态对账只需替换脚本名。

```bash
python scripts/audit_ml_signal_contract.py \
  --config configs/local.yaml --snapshot data/snapshots/your-snapshot \
  --universe csi300 --start 2023-01-01 --end 2024-12-31
```

- 先看 `as_of`。静态脚本默认选最后一个有选股记录的信号日。ML 脚本优先选最近一次能关联开盘记录的信号日。加 `--as-of YYYY-MM-DD` 可指定日期。
- 两个脚本固定训练 252 日、测试 63 日、步长 63 日。日线起点为 `--start` 前 403 个自然日。ML 脚本用 `multifactor.ml_serving.horizon` 训练并标记模型，默认 10 日。每个窗口的模型放在临时目录，退出时自动清理。
- [对账逻辑](../scripts/audit_common.py)沿用回测记录中的旧持仓，按[调仓记录](backtest.md#一次调仓如何对账)核对下表。差额方向为信号权重减去对照权重。

| 先看什么 | 字段 | 如何判断 |
|---|---|---|
| 名单 | `target_match` | 只比较股票集合。不同先看增减名单和 `factor_data_diag` |
| 委托 | `max_abs_submitted_weight_diff` | 比较目标权重和实际提交的权重。有差异时检查过滤、成分变化和仓位缩放 |
| 开盘后持仓 | `max_abs_weight_diff` | 比较目标权重和开盘成交后的持仓快照。有差异时核对[开盘估值](backtest.md#没有交易时权重为什么也会变)、拒单和费用 |

同一时刻的日期与零点时间戳按同一条信号核对。若旧持仓、窗口或同一因子权重冲突，脚本停止。信号权重必须覆盖目标名单且不能多出其他股票。

**空字典和空值含义不同。** `execution_weights: {}` 表示已确认空仓。缺执行记录时，`execution_date`、`execution_weights` 和对应差额均为 `null`。缺委托记录时委托字段也为 `null`。读取 JSON 的程序要先判断是否为 `null`，再比较数字。
