---
name: jq-train-ml
description: 使用示例因子和合成行情训练 LightGBM，检查训练验证边界、样本量、早停及预测列顺序。适合验证框架训练流程或排查模型退化。
---

# 训练与验证模型

执行大批量任务前按[内存预算与动态调整](../jq-workflow/SKILL.md#内存预算与动态调整)检查余量。扩大样本前先估算特征矩阵和拟合时的额外用量。

从仓库根目录运行，依赖 `python -m pip install -e '.[ml]'`。下例调用框架内部训练函数，在内存中完成训练和下一交易日的截面打分。示例种子用于复现，所有行情均由 `run_demo` 合成。

```bash
python - <<'PY'
from jq_framework.backtest.walk_forward import _train_ml_model
from jq_framework.config.loader import load_config
from jq_framework.examples.run_demo import _synthetic_prices
from jq_framework.factors.composite import load_factor
from jq_framework.factors.composite_ml import composite_score_ml

prices = _synthetic_prices(n_sym=60, n_days=320, seed=42)
train = {symbol: frame.iloc[:-1] for symbol, frame in prices.items()}
specs = load_config('configs/example.yaml')['multifactor']['factors']
factors = [(load_factor(spec), spec['weight']) for spec in specs.values()]
options = {"n_estimators": 30, "num_threads": 1, "seed": 42}
model, columns, diag = _train_ml_model(train, factors, horizon=5, ml_cfg=options)
print(columns, diag)
if model is None:
    raise SystemExit("训练未产出模型，请检查诊断")
scores = composite_score_ml(prices, factors, model, columns, ml_cfg=options)
assert scores.notna().all() and len(scores) == len(prices)
print(scores.nlargest(5))
PY
```

1. 核对每个标的按日期升序排列。训练只使用预留日以前的行，预测时才加入最后一日。训练标签依赖未来价格，只有标签已到期的样本才可用于拟合。停牌可能推迟实际到期日。
2. 记录 `diag` 中的状态、训练和验证行数、最佳轮数。缺样本先看因子预热、采样频率和标签到期日。早停退化时核对验证区间和各随机种子的诊断。
3. 预测复用返回的 `columns` 顺序、特征变换和模型配置。该示例进程退出后模型即释放。评估历史表现时按窗口重新训练，调用 `run_walk_forward` 并设置 `multifactor.walk_forward.weighting` 为 `ml`。
