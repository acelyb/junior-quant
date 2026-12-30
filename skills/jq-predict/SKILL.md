---
name: jq-predict
description: 使用 junior-quant 计算指定日期的截面分数和目标组合，核对持仓变化、模型日期、可执行权重与预测输出。适用于离线预测及历史信号复算。
---

# 运行预测

从仓库根目录运行。先确认信号日、可见行情、持仓输入、合成方式和输出目录。需要演示预测时使用以下内存示例，避免覆盖已有报告。

```bash
python - <<'PY'
from jq_framework.config.loader import load_config
from jq_framework.examples.run_demo import _synthetic_prices
from jq_framework.signals.daily_portfolio import run_daily_portfolio

cfg = load_config('configs/example.yaml')
mf = cfg['multifactor']
mf['backtest'] = cfg['backtest'].copy()
mf['combine'] = 'flat'
mf['select']['turnover_buffer'] = 0
prices = _synthetic_prices(n_sym=60, seed=42)
day = prices['SYM00']['date'].iloc[-1]
result = run_daily_portfolio(cfg, price_dfs=prices, weighting='static',
                             as_of=day, read_only=True, verbose=False)
print(result['as_of'], result['target'][:5], result['weight_status'])
assert len(result['target']) == mf['select']['top_n']
PY
```

## 核对期货日报和组合清单

按[期货信号说明](../../docs/signals.md#期货日报和组合清单怎么看)核对策略、日期和品种。自建连续行情下先检查主力代码与原始收盘价，再按[风控后的目标权重](../../docs/risk.md#期货如何换算成手数)复核整手保证金。遇到 X0 兜底或无法换算时先查行情和合约规则。用 `python -m unittest -v tests.futures.test_account_replay` 离线复现换月算例。

## 生成报告

先核对[输入与返回字段](../../docs/data-contracts.md#3-每日组合返回哪些信息)。带旧仓时先将示例的缓冲改为整数名额，确认实际生效的分池设置。

已有自己的配置和行情缓存时，使用下列入口。示例中的日期和缓存起点需替换为目标交易日和实际数据键。`--read-only` 限制行情读取，命令仍会在 `daily_signal.output` 的父目录写入或覆盖 `daily_portfolio.txt`。

```bash
python -m jq_framework.signals.daily_portfolio --config configs/local.yaml --weighting static --read-only --as-of 2025-06-30 --data-start 2019-01-01
```

- `--weighting` 可用 `static`、`ic`、`ml`。此命令的 `ic` 和 `static` 都按配置做线性打分，不会现场估计 IC 权重。ML 需要与配置、因子清单和日期相符的已保存模型。`--as-of` 截断行情，历史回放还应让模型目录指向当时可用的版本，并核对当日成分。
- 无持仓参数按新建仓计算。已有仓位用 `--holdings 000001,600519`，或传入 `--positions-json '{"000001":{"entry_price":10.0,"entry_date":"2025-06-03"}}'`。示例金额仅说明格式，成本缺失时检查 `cannot_compute`。
- 核对 `as_of`、`factor_data_diag`、`new`、`kept`、`removed` 和 `position_status`。检查 `weights`、`executable_weights` 与 `tradability` 的差异。收盘预测给出目标，下一交易日实际成交还取决于开盘报价、限制及可用资金。
