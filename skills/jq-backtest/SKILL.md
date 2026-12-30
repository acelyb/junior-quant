---
name: jq-backtest
description: 使用 junior-quant 的固定方向组合或走步回测引擎做离线冒烟、历史样本外回放或对照实验，检查训练窗口、调仓与净值统计。
---

# 运行走步回测

执行大批量任务前按[内存预算与动态调整](../jq-workflow/SKILL.md#内存预算与动态调整)检查余量。扩大回测前计入历史序列缓存和内部子进程。

在仓库根目录使用带 `ml` 依赖的 Python。先固定标的池、日期、费用、训练天数、测试天数、滚动步长和标签跨度。`horizon` 控制标签跨度，单层常规调仓周期由 `multifactor.select` 控制。启用分层后逐层核对 `multifactor.layers`。

## 先检查分窗参数

按[分窗规则](../../docs/backtest.md#走步窗口如何衔接)核对训练期、测试期和步长，三者均用正整数。需要测试窗首尾相接时显式设置 `step_days=test_days`。期货组合跑全样本时省略全部三项，分窗时同时传入训练期和测试期。股票走步、健康卡和流水线的命令行各有固定默认值。

股票先查 `window_reports`，逐窗核对实际结算日数和 `gap_days`。重叠日按新窗口检查收盘信号，空档期检查风控和待卖。期货逐窗扣除价格基点，核对 `per_window` 的收益日期。两条路径都要检查净值日期严格递增，发现重复时回查原始分窗和成交，禁止直接对净值文件去重。

收到参数错误时先核对选项，避免用零表示省略。若提示分窗切片为空，再查日期范围和样本外起点。离线检查可运行 `python -m unittest tests.test_window_parameters tests.test_window_continuity tests.test_walk_forward_windows tests.futures.test_futures_failures`。

## 纯离线示例

以下代码只替换成分和日线取数，用合成数据运行真实的走步引擎。示例 YAML 的日期在顶层 `backtest`，走步引擎读取 `multifactor.backtest`，因此在内存复制日期并设置示例合成方式和整数缓冲名额。

```bash
python - <<'PY'
from unittest.mock import patch
from jq_framework.backtest import walk_forward as wf
from jq_framework.config.loader import load_config
from jq_framework.examples.run_demo import _synthetic_prices

cfg = load_config('configs/example.yaml')
mf = cfg['multifactor']
mf['backtest'] = cfg['backtest'].copy()
mf['combine'] = 'flat'
mf['select']['turnover_buffer'] = 0
mf['walk_forward']['weighting'] = 'ml'
mf['walk_forward']['ml']['num_threads'] = 1
prices = _synthetic_prices(n_sym=60, n_days=360, seed=42)
with (patch.object(wf, 'get_index_constituents', return_value=list(prices)),
      patch.object(wf, 'get_batch_daily', return_value=prices)):
    result = wf.run_walk_forward(cfg, train_days=200, test_days=60, step_days=60,
                                 horizon=5, read_only=True, verbose=False)
print(result['n_windows'], result['n_days'], result['max_drawdown'])
assert result['n_windows'] == 2 and result['n_days'] == 120
PY
```

## 使用历史缓存

先核对[配置层级和覆盖规则](../../docs/configuration.md#三个容易用错的地方)。旧仓参与排名时缓冲必须是整数名额。

使用自己的配置和真实数据时，移除 `patch` 和合成行情，保留 `read_only=True` 只读缓存。也可以在补齐上述配置后运行下列 CLI，默认允许取数，设置 `QUANT_STRICT_CACHE=1` 强制从缓存读取。

```bash
QUANT_STRICT_CACHE=1 python -m jq_framework.backtest.walk_forward --config configs/local.yaml --train-days 200 --test-days 60 --step-days 60 --horizon 5
```

- 日线缓存起点取 `multifactor.backtest.start` 向前推 `int(train_days * 1.6)` 个自然日。要严格固定首个样本外日期，另设 `multifactor.backtest.oos_start`。
- 先看 `universe_metadata` 的成分来源、`window_reports` 的训练和测试边界。按当时成分重放需要有生效日期的历史名单。使用当期名单回填时要标明偏差。
- API 可传 `persist_nav` 指定新的 Parquet 路径，核实文件存在及 `date`、`nav`、`bench_nav` 三列。比较两组时保持相同样本和费用，报告扣费收益、基准、最大回撤、换手、拒单和有效窗口数。合成示例仅用来验证运行流程。

## 股票开盘成交核对

需要从训练一路查到收盘净值时，运行[股票模型端到端验收](../../docs/code-quality.md#股票模型端到端验收)。多股场景先对照委托和开盘后持仓，再核对[资金分配](../../docs/code-quality.md#多股账户的资金怎样核对)。分别检查止损、止盈再投资以及普通卖出的回款。

固定方向组合用 `python -m unittest tests.test_portfolio_valuation tests.test_stock_rebalance_calendar` 离线复查。按[账户输出说明](../../docs/backtest.md#固定方向组合怎样记账)核对实际持仓和成交费用。目标名单中可能有未成交的买单，名单外也可能有待卖持仓。

单层走步回测先对照[调仓记录](../../docs/backtest.md#一次调仓如何对账)，再按[买入预算](../../docs/backtest.md#开盘时哪些钱能买入)核对冻结仓位、可用资金和手续费。缺少收益明细时，按[缺价规则](../../docs/backtest.md#缺报价时怎样计算收益)检查昨收、今开和今收。跨日卖出受阻时按[估值算例](../../docs/code-quality.md#单层走步跨日持仓估值)复算持仓市值和现金。核对隔夜收益用昨收权重，核对交易用今开市值，核对日内收益用成交后权重。

无有效模型时，按[清仓算例](../../docs/code-quality.md#无模型窗口的清仓与拒单)检查成交量和实际卖出日。区分行情没有 `volume` 列与当日成交量缺失。后者会拒单，持仓仍按有效价格估值。核对 `rejected_sells`、`total_cost` 和恢复选股日期。需要逐笔退出记录时同时开启 `collect_exit_pnls=True` 和 `collect_exit_events=True`。

当卖出受阻而剩余现金很小时，先核对现金与目标总仓位各自的余量。检查预算归零后成交记录、买入拒单、手续费和下次止损再投资名单。用真实微量余额和小额目标分别复查，勿按单笔金额过滤历史明细。

运行 `python -m unittest tests.test_stock_open tests.test_stock_open_accounting tests.test_stock_open_missing tests.test_stock_valuation tests.test_walk_forward_liquidation` 离线复查。

## 股票收益归因

按[评分归属规则](../../docs/backtest.md#哪次评分获得持有期收益)检查开盘前后的收益。隔夜收益先计入原持仓，再按实际执行的目标更新评分。连续入选即使没有成交也应切换评分。分层按层名核对 `layer_executions`，避免用合并持仓推断某一层的退出时间。旧记录缺少执行依据时用相同输入复跑，保留原报告。

按[因子贡献规则](../../docs/backtest.md#每个因子贡献了多少收益)核对回归和均值使用同一批有效股票。先查 `skipped_periods` 中的样本数、常数列或线性相关等原因，再比较各因子的有效期数和平均贡献。缺少 `summary` 时不要填零。旧报告需保留，跨版本比较用相同输入重算。

离线验证使用 `python -m unittest tests.test_stock_regression tests.test_stock_attribution tests.test_window_continuity tests.test_layered_valuation`。

## 分层股票走步核对

先确认 `multifactor.layers.enabled`。关闭时沿用单层检查。开启时按[分层周期与资金](../../docs/backtest.md#为什么要分快慢层)检查各层有效因子、调仓日和待卖。分层与 `ml`、`ridge` 互斥。初始资金均分，逐日按市值结转，未到期的层不因其他层调仓而恢复等权。

开启 `attribution=True`，逐层按 `layer_fills` 的 `weight` 核对股数和现金，按 `market_weight` 复算对外费用。与按股票汇总的 `daily_returns` 核对收益。止盈止损和再投资分别计费。运行 `python -m unittest tests.test_layered_valuation tests.test_walk_forward_liquidation tests.test_stock_rebalance_calendar` 离线复查。

## 期货回测异常

使用 `volparity_capped` 时，先查[板块份额](../../docs/backtest.md#板块权重上限怎样生效)的分母和活跃板块数，再区分风控前目标与风控后持仓。按[板块算例](../../docs/code-quality.md#板块预算怎样验算)运行 `python -m unittest tests.futures.test_capped_weight tests.futures.test_sector_budget`。

遇到来源、日期或导出结果不一致，先按[入口流程](../../docs/backtest.md#回测入口怎样组织数据)核对显式参数、起点过滤和交易日并集。运行 `python -m unittest -v tests.futures.test_portfolio_entry`，按[入口算例](../../docs/code-quality.md#回测入口怎样验算)检查分窗与四份 CSV。

隔日调仓时，按[窗口流程](../../docs/backtest.md#每个测试窗口怎样运行)分别核对每日方向和调仓日权重。用 `python -m unittest -v tests.futures.test_window_execution` 检查非调仓日持仓、因子预算和[两条风控净值](../../docs/code-quality.md#隔日调仓时怎样验算)。

先运行 `python -m unittest -v tests.futures.test_account_replay`，按[期货账户端到端验收](../../docs/code-quality.md#期货账户端到端验收)逐日核对换月、调仓费用和保证金。回测按连续权重结算，整手清单另查[合约换算价](../../docs/signals.md#期货日报和组合清单怎么看)。

按[调仓数据边界](../../docs/backtest.md#调仓时能看到哪些数据)核对方向、展期输入和权重。固定一个完整测试窗，追加未来行情后复跑，逐日对照该窗的持仓、费用和净值。使用 `decorr_vol_parity` 时先截到结算日前，再取每个品种的最近 60 条收益。首次有结算价当天按[价格切换规则](../../docs/backtest.md#首次出现结算价时如何切换)核对两列报价。离线验收用 `python -m unittest tests.futures.test_futures_asof tests.futures.test_decorr_weight tests.futures.test_factor_settlement`。

按[期货交易费](../../docs/backtest.md#期货交易费怎么算)核对每次调仓。用上次执行仓位和本次风控后仓位复算成交额，检查退出品种、空头和换向。单边总费率为正时，费用率应等于报表换手率的两倍乘以单边总费率。若后续仓位也变了，先查扣费后净值是否触发风控。保留历史报告，按[费用算例](../../docs/code-quality.md#期货交易费用验收)运行 `python -m unittest tests.futures.test_futures_trade_cost tests.futures.test_sizing`。

复查[极端日](../../docs/backtest.md#换月时怎样判断极端日)时，先核对各品种的换月日期和执行权重。换月观察留空，同日其他持仓仍可触发。用实际仓位的扣费前收益复算剔除后年化。保存旧报告，按[离线算例](../../docs/code-quality.md#期货极端日验收)运行 `python -m unittest tests.futures.test_extreme_rolls tests.futures.test_extreme_day tests.futures.test_rollover_pnl`。

核对[持仓天数](../../docs/backtest.md#持仓天数为什么有两组)时，用 `per_window` 的起止日期切分每日执行权重。每窗重建仓位，空仓和反手都结束原持仓。对照历史报告时用 `avg_direction_days` 对应旧版的 `avg_hold_days`，保留旧文件。离线复查用 `python -m unittest tests.futures.test_holding_windows tests.futures.test_hold_days`。

按[期货回测何时停止](../../docs/backtest.md#期货回测何时停止)判断缺失项。保留严格缓存设置，核对异常中的文件名。策略或归因报错时先复现首个异常。核对缺失交易规则时使用的默认保证金比例。按[因子净值计算规则](../../docs/backtest.md#期货因子净值怎么算)核对换月日和相邻日期。先把各品种当天的贡献相加，再按日期复利。用 `python -m unittest tests.futures.test_factor_settlement tests.futures.test_rollover_pnl` 复查。

多窗口对照应分别验证[汇总净值和段内原值](../../docs/backtest.md#分窗归因怎样拼接)。对照同一回测的健康卡和 `factor_stats`，逐因子核对累计收益与夏普。按[健康卡权重规则](../../docs/backtest.md#健康卡怎样确定当天的因子权重)从每窗期初本金 1 还原首笔收益。检查当天权重只用此前的结算日，移除因子时其余权重和统计日期不变。保留历史报告，指定新的 `--out` 路径。用 `python -m unittest tests.futures.test_health_timing tests.futures.test_futures_failures tests.futures.test_roll_yield_failures tests.futures.test_factor_health` 离线验证。
