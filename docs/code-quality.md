# 代码质量与提交检查

[文档索引](README.md) · [开发工作流](../skills/jq-workflow/SKILL.md) · [提交、推送与合入](../skills/jq-git/SKILL.md) · [检查配置](../pyproject.toml)

## 先确定验收范围

按[验收技能](../skills/jq-validation/SKILL.md#选择等级)选取影响最大的等级。例如，修正说明中的错字按 L1，调整诊断工具的退出码按 L2，改变开盘成交或手续费计算按 L3。重构即使不改接口，也要按受影响的行为定级。

提交前完成本页检查，按[交付判断](../skills/jq-validation/SKILL.md#交付判断)列明通过项、差异和未验证范围。

## 第一次使用

在仓库根目录用 Python 3.12 创建独立开发环境。安装需要联网。已有环境可以跳过创建步骤，先确认激活的是本项目的环境。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,data,ml,backtrader]'
python -m pip check
pre-commit validate-config
```

如需每次提交自动检查，在激活环境后运行一次以下命令。以后打开新终端，先运行 `source .venv/bin/activate`。

```bash
pre-commit install
git config --local commit.template .gitmessage
```

[钩子配置](../.pre-commit-config.yaml)包含公开文件、Python 质量和提交信息检查。已有普通 Git 钩子时，pre-commit 默认把旧钩子保留为 `.legacy` 并一起运行。旧守卫可能重复检查。不要用覆盖安装。只需公开守卫时可单独用 `sh scripts/install_guard.sh`，遇到已有钩子会停止。

## 每次改完代码

每批完成后先运行 `bash scripts/check_quality.sh --worktree` 和受影响的测试。`--worktree` 用临时索引抓取当前磁盘上的 Python 文件和 `pyproject.toml`，包括未跟踪且未被忽略的新文件。默认相对 `HEAD` 检查，在选项后加 `origin/main` 可包含分支差异。部分暂存的文件按磁盘内容检查，真实暂存区保留原样。准备提交时另查暂存版本。

1. 按路径暂存要提交的文件，用 `git diff --cached` 核对内容。未跟踪、未暂存的改动不在本次检查范围内。
2. 运行 `pre-commit run`。它临时隐藏未暂存改动，结束后还原。按报错的文件和行号修复，重新暂存后再检查。提交信息在实际提交时单独检查。
3. 运行相关测试。准备 PR 时，在没有未暂存 Python 和配置改动的情况下执行下面的完整检查。

```bash
git fetch --no-recurse-submodules origin
base=$(git merge-base origin/main HEAD)
python scripts/guard_public.py --base "$base"
bash scripts/check_quality.sh origin/main
python -m coverage run -m pytest -q tests
python -m coverage report
```

[PR 检查](../.github/workflows/quality.yml)对目标为 `main` 的 PR 运行，按 PR 源版本和目标版本的共同祖先计算差异。上面的本地命令还会包含暂存内容。遇到找不到共同祖先时先检查分支和浅克隆历史。

| 检查 | 哪些情况需要处理 |
|---|---|
| [公开守卫](../scripts/guard_public.py) | 检查新增和修改的文件路径与正文。新文档先核对公开范围，再更新索引和允许清单 |
| [增量检查](../scripts/check_quality.sh) | diff-quality 按 Ruff 报告的行号筛选新增和修改行。新文件及重命名目标还要整文件通过 Ruff、格式和 mypy 检查 |
| `python -m mypy` | 固定检查配置中列出的 11 个文件。跳过未列出的导入实现，忽略缺失的导入类型信息 |
| pytest 与 coverage.py | pytest 兼容现有 unittest 用例。失败的测试拦截 PR 检查，覆盖率统计 `jq_framework` 的语句和分支，暂不设最低值 |

Ruff 覆盖行宽、命名、导入顺序、类型标注和文档字符串等规则。错误定位在未改动行时可能漏报。审查时按 [Google Python 规范](../skills/jq-workflow/SKILL.md#google-python-编码与审查规范)复核接口、异常处理和资源释放。用 `ruff format --diff 文件路径` 预览格式差异，避免重排无关代码。

## 首次盘点与修复顺序

用本页环境和本次配置扫描基于 `862d3cc` 的工作树。下列命令用于全量盘点，发现历史问题会返回非零。告警数按规则计，同一行可有多条。

```bash
ruff check --statistics .
ruff format --check .
ruff check --select C901 .
python -m mypy jq_framework
```

| 范围 | 首次结果 |
|---|---|
| 130 个 Python 文件 | Ruff 4,204 条，其中行宽 2,537 条，宽泛异常捕获 78 条。111 个文件有格式差异 |
| 框架包 | mypy 检查 61 个文件，44 个文件共 211 条问题 |
| 函数复杂度 | 57 个函数的圈复杂度超过 10，仅供拆分评估 |
| 测试 | 300 个用例通过，语句与分支综合覆盖率 46.1% |

1. **已修复首批问题。** [健康卡](../scripts/futures_factor_health.py)在默认因子池为空时返回空表。[缓存扫描](../scripts/scan_cache_coverage.py)使用统一配置，按最早日期检查起点，删除了未执行的占位表达式。四条 F821 已清零。用 `python -m unittest tests.test_diagnostic_scripts` 复查。
2. **再查异常和复杂函数。** 先核对取数失败是否被当成空数据。拆分[开盘执行](../jq_framework/backtest/execution.py)或[走步循环](../jq_framework/backtest/futures_walk_forward.py)前，固定输入并对比逐日输出和资源占用。
3. **逐模块扩大检查。** 在改动涉及的模块补类型、文档和边界用例。整文件类型检查通过后再加入 mypy 清单，格式整理独立提交。

### 异常处理进度

[期货回测](backtest.md#期货回测何时停止)已区分必需缓存缺失、取数降级和计算失败。[回归测试](../tests/futures/test_futures_failures.py)覆盖错误传递、部分归因列缺失、单窗与多窗健康卡和引擎的一致性，以及全部因子剔除后的报告输出。另有[展期取数测试](../tests/futures/test_roll_yield_failures.py)检查部分失败、全部失败和缓存保护。

[股票因子](scoring.md#缺值和计算失败怎么区分)已区分预热缺值和计算失败。[批量行情](data.md#股票批量取数失败怎么办)保留失败分类与独立清单。用 `python -m unittest tests.test_stock_factor_inputs tests.test_stock_batch_inputs` 离线验证。

[历史信号对账](signals.md#如何核对历史信号)用信号日关联开盘后持仓。用 `python -m unittest tests.test_signal_evidence tests.test_ml_history_gate tests.test_stock_open` 离线检查拒单空仓、缺报价留仓和缺执行记录。

[股票开盘执行器](backtest.md#开盘时哪些钱能买入)已纳入 mypy 检查。[现金账测试](../tests/test_stock_open_accounting.py)按成交明细独立核对现金、持仓和手续费。[缺价测试](../tests/test_stock_open_missing.py)检查两种缺值表示下的风控、成交和收益。

## 走步分窗参数

基线 `5521857` 中，步长为零可能导致股票回测不断添加同一窗口，期货组合也可能把零步长当成默认值。只提供训练期或测试期时，期货组合可能直接跑全样本。现行规则见[走步窗口如何衔接](backtest.md#走步窗口如何衔接)。

运行 `python -m unittest tests.test_window_parameters tests.test_walk_forward_windows tests.futures.test_futures_failures`。测试在第一次非法切片时立即中止，避免旧实现持续分配内存。种子 8131 的算例先枚举所有能放下完整测试期的起点，再按步长抽取，逐窗比对训练和测试日期。期货另核对省略步长与显式指定测试期长度的结果。

## 无模型窗口的清仓与拒单

基线 `4629898` 在单层走步清仓时只拦截零成交量。成交量缺失、为负数或无穷大时，可能提前卖出并扣费。普通调仓也可能放过正无穷成交量。现在两条路径共用[开盘报价检查](backtest.md#开盘时哪些钱能买入)。

假设甲、乙各持一股，初始各值 100 元，卖出费率为 2%。进入无有效模型的窗口后，甲连续两天成交量缺失，乙首日以 100 元卖出，净回款为 98 元。甲两天的收盘价分别为 108 元和 106 元，账户价值依次为 206 元和 204 元。第三天甲恢复交易，以 105 元卖出，账户剩 `98 + 105 × 0.98 = 200.90` 元。三天合计拒单两次，只在第一天和第三天扣费。

运行 `python -m unittest tests.test_stock_open_accounting tests.test_stock_valuation tests.test_walk_forward_liquidation`。核对卖出日期、逐日净值、费用和恢复选股的时点。复核旧报告时保留原始行情和报告，使用新路径保存结果。

## 分层走步成交与估值

旧版 `99fb113` 会按实际买到的股票数重新均分仓位。假设某层有 200 元，计划等额买甲、乙，买入费率 1%。甲涨停买不到，乙开盘 100 元，收盘 108 元。只买一股乙，付费 1 元，现金剩 99 元。收盘净值应为 `(99 + 108) / 200 = 1.035`，旧版为 `1.0692`。

运行 `python -m unittest tests.test_layered_valuation tests.test_walk_forward_liquidation tests.test_stock_rebalance_calendar`。用[分层账本测试](../tests/test_layered_valuation.py)核对固定周期、逐层持股、拒单、同股抵扣和跨窗清仓。种子 942 的算例用现金和股数重建四个窗口的逐日净值及费用。评估旧报告时保留原件，按[分层成交记录](backtest.md#两层交易同一只股票怎么对账)定位差异。

## 固定方向组合成交与估值

[固定方向组合](backtest.md#固定方向组合怎样记账)已纳入 mypy 检查。旧版 `4c18af9` 在调仓时按目标名单重建账户，可能移除卖不出的股票，也可能对未成交的买单收费。复用下节连续跌停算例，旧版在第一天移除了甲，第二天净值停在 `0.95`。正确结果为 `0.905`。

运行 `python -m unittest tests.test_portfolio_valuation tests.test_stock_rebalance_calendar`。按[组合账本测试](../tests/test_portfolio_valuation.py)核对缺价、待卖、新目标、费用、止损再投资和闲置现金。对照历史报告时保留旧版结果，分别记录代码版本、行情和费率。

## 单层走步跨日持仓估值

**修复范围**　[单层走步](backtest.md#没有交易时权重为什么也会变)按开盘和收盘市值更新权重。旧版以 `4cd02de` 为对照，历史结果保留原口径。

**复现**　初始净值为 1，甲乙各占一半，昨收均为 100。忽略费用，关闭止盈止损和组合缩放。首日开盘提交空目标清仓，乙以 100 卖出。甲连续两日跌停，开收盘价格依次为 90 和 81。第二天不提交新目标，继续尝试卖甲。

| 时点 | 现金与持股市值 | 按股数核对的修复值 | 旧版净值 |
|---|---|---:|---:|
| 第一日收盘 | 0.5 + 0.45 | 0.95 | 0.95 |
| 第二日收盘 | 0.5 + 0.405 | 0.905 | 0.9025 |

[单层走步循环](../jq_framework/backtest/walk_forward.py)旧版把成交后的权重沿用到下一期。第一天收盘时，甲的实际占比已变成 `0.45 / 0.95`，账本仍为 50%。次日继续按一半仓位计提 10% 的跌幅，得到 `0.95 × 0.95`。相同问题也会影响隔夜跳空后的卖出金额、费用和可用资金。无有效模型时的清仓路径另有估值逻辑，需单独核对交接日。

**复验**　在仓库根目录运行 `python -m unittest tests.test_stock_valuation tests.test_stock_open tests.test_walk_forward_liquidation`。[独立账本](../tests/test_stock_valuation.py)按股数、市价和现金还原净值，覆盖连续跌停、恢复成交、部分减仓、双边费用、缺价、组合缩放和跨窗清仓。

比较新旧回测时，先核对委托，再用开盘市值复算每只股票的实际权重。若它从目标下方移到上方，原计划加仓可能变成减仓。按成交逐笔检查资金和费用，保留能够解释差异的明细。

## 跨窗结算与归因

运行 `python -m unittest tests.test_window_continuity tests.test_stock_rebalance_calendar tests.test_performance tests.futures.test_futures_failures`。对照[窗口衔接规则](backtest.md#走步窗口如何衔接)核对下列结果。

- **股票重叠**　测试 4 天、步长 2 天，共 6 个交易日。持仓只涨一次，从 100 到 105。基线 `1a637ea` 结算 8 次，累计收益 10.25%，净值文件有 12 行。修复后应为 6 行，累计收益 5%。
- **股票空档**　两个 3 天测试窗之间隔 2 天。持仓只在空档从 100 涨到 108。旧版漏记这 8% 收益。应有 8 个收盘净值、6 个选股日。另查止损、受限待卖、失效清仓和已撤销目标的归因。
- **逐日核账**　种子 12031 的无费用样本以 100 买入一股。按当日价格除以 100 复算净值，按各窗起止价格复算收益。股数法与逐日复利的舍入顺序不同，净值和收益率的绝对误差上限均为 `1e-13`。
- **期货重叠**　8 个测试日期中首日是基点。测试 4 天、步长 2 天时，三窗应分别结算 2、2、3 天。核对组合、基准、费用、保证金和因子归因日期。

旧报告保留原样。复核时固定日期、配置、缓存和费用，另选输出路径。先查逐日日期与成交，再比较累计收益和年化指标。

## 期货因子逐日结算

运行 `python -m unittest tests.futures.test_factor_settlement tests.futures.test_rollover_pnl tests.futures.test_futures_failures tests.futures.test_factor_health`。按[因子净值计算规则](backtest.md#期货因子净值怎么算)核对以下结果。

- **同日抵消**　两个等权做多品种分别涨跌 10%。基线 `e0ac73f` 的因子净值为 0.9975，正确值为 1。
- **换月**　单品种在换月日从 100 降到 50，次日涨到 51。旧版因子净值先降到 0.5。剔除换月日后应先保持 1，次日升至 1.02。分别检查自建序列和带辅助标记的主连。
- **独立账本**　种子 13037 用分数精确计算三个品种的盈亏，按 4∶2∶1 分配预算。逐日核对多空两个方向，覆盖错开换月、缺行情和非有限收益。浮点复利与精确分数的净值绝对误差上限为 `1e-13`。健康卡夏普涉及样本标准差和年化，绝对误差上限为 `1e-12`。
- **兼容性**　固定信号和费用，开关归因后逐日对比组合净值、品种权重、换手、费用和保证金。旧健康卡另存，复核时使用新输出路径。

## 股票评分与持有期收益

运行 `python -m unittest tests.test_stock_attribution tests.test_window_continuity tests.test_layered_valuation`，按[评分归属规则](backtest.md#哪次评分获得持有期收益)检查调仓边界。

- **连续调仓**　同一只股票连续三次入选。三次开盘价依次为 100、105、110，最后收盘价为 111。基线 `ac204b3` 漏掉前两个周期，三段收益应依次为 `105/100 − 1`、`110/105 − 1` 和 `111/110 − 1`。
- **独立核账**　种子 14031 的合成样本包含 24 个测试日。按相邻开盘价和末日收盘价计算 23 个周期，分别核对单层和分层。逐段复利与端点比值的浮点舍入顺序不同，收益率绝对误差上限为 `1e-13`。
- **拒单和跨窗**　检查未买入目标、跌停待卖、失效清仓和空档撤单。快慢层共享同一只股票时，核对每层自己的评分、持有区间和退出日。
- **兼容性**　对比开关归因、分窗重叠和存在空档时的组合净值、订单、成交、费用与基准。逐股收益用于回归，不能用它替代扣费后净值。

## 股票因子贡献与有效样本

运行 `python -m unittest tests.test_stock_regression tests.test_stock_attribution`，按[贡献计算规则](backtest.md#每个因子贡献了多少收益)逐项核对。

- **单位**　五只股票评分为 1 到 5，收益为 1% 到 5%。基线 `ed41e69` 报约 4.24%，评分乘 10 后报约 42.43%。两次都应为 3%。
- **样本**　两个因子的平均评分分别为 3 和 2，每分对应 +1 和 −2 个百分点，截距为 0.5%。两项贡献应为 +3% 和 −4%，平均收益为 −0.5%。添加一只第一项评分为 1000、第二项评分或收益缺失的股票，两项贡献都应不变。
- **无法估计**　五只有效股票不足以估计四个因子。常数列、重复列、能用截距和其他列表示的评分也要跳过。混合有效期和无效期时核对跳过原因、有效期数与正贡献占比。所有股票同涨 2% 时，收益全部由截距解释，各因子贡献和正贡献占比均为零。
- **数值误差**　种子 15041 生成 32 组已知斜率和截距的样本，改变评分单位和股票顺序，逐项比较贡献。最小二乘与直接计算的舍入顺序不同，收益率绝对误差上限为 `1e-13`。

## 期货健康卡的收益与权重时点

运行 `python -m unittest tests.futures.test_health_timing tests.futures.test_factor_health tests.futures.test_futures_failures`，按[健康卡权重规则](backtest.md#健康卡怎样确定当天的因子权重)核对。

- **首笔结算**　每窗从 1 开始。先跌 10%，再涨 1% 和 2%，窗口终值为 0.92718。基线 `af5d9ba` 漏掉首笔亏损，记为正贡献。包含三笔收益后，日均收益为负，应记为非正贡献。
- **突发涨跌**　甲乙前三笔收益均为 0、1%、−1%。用三天预热，第四天均持平，第五天分别涨 20% 和 1%，第六天均跌 2%。计入组合的三笔收益应为 0、10.5%、−2%，年化信息比率约为 8.204。改变第五天的涨跌，前五天的权重都应不变。
- **独立核账**　用种子 16037 生成四窗、每窗 40 天的三因子收益。每天只取此前最多 16 天，满 4 天后用样本标准差手算权重。分别核对完整组合和每次清零一个因子后的信息比率。复利反推和滚动计算会产生舍入差异，收益率与权重绝对误差上限为 `1e-13`，年化指标为 `1e-11`。
- **完全对冲**　种子 16038 生成 100 天的收益，另一列逐日取相反数。两项权重相等，组合信息比率与残差夏普都应为零。另用十亿分之一量级的日收益检验真实的小波动仍被保留。
