# 模型与每日信号 · 怎样重用一次训练

[系统架构](README.md) · [因子和策略](scoring.md) · [训练示例](../skills/jq-train-ml/SKILL.md) · [预测示例](../skills/jq-predict/SKILL.md)

回测要回答“当时能学到什么”，所以每个窗口重新拟合。每日预测要回答“用已有模型给今天的数据打几分”，所以加载已保存的模型。训练、保存和预测可以单独调用。

## 训练怎样切分数据

[走步引擎](../jq_framework/backtest/walk_forward.py) 中的常规 LightGBM 路径分四步。下面的日期都指数据日期。

1. `_build_train_xy` 每个采样日构造一组股票特征。每行对应一只股票的一天，标签是该股随后指定条数日线的收盘收益，公式为 `未来收盘价 / 当日收盘价 − 1`。停牌会推迟实际终点。数据截止时尚未到期的行不能参加拟合。
2. `_train_ml_model` 用末段采样日验证，按日期把同一天的股票分在一起。首次拟合还要排除标签终点晚于验证首日的早期行，防止提前看到后面的收益。
3. 有验证集时，各个随机种子独立观察误差，连续多轮没有改善就停止。验证选出的最佳轮数不超过一轮时剔除该成员。样本总数不足会停止训练。总量足够但切分后训练行不足时可改用全部样本定长训练。
4. 开启 `refit_full_sample` 后，按各自选定的轮数用完整已到期样本重新拟合。多成员预测取均值。后续独立测试期才能检验这个最终模型。

回测也支持岭回归，复用训练矩阵但更换拟合器。下面的文本文件存取针对 LightGBM。新增拟合器时，分别检查训练返回值、`predict` 接口和保存格式。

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
