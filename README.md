# junior-quant

用 Python 研究 A 股和期货。你可以给一组股票打分、用历史行情模拟交易，也可以把期货策略给出的多空方向换算成手数。

[快速开始](#快速开始) · [第一次运行](docs/getting-started.md) · [文档索引与系统架构](docs/README.md) · [按任务查指南](#操作指南) · [扩展接口](#扩展接口) · [开发约定](AGENTS.md)

## 快速开始

使用 Python 3.10 或更高版本，在独立环境中安装。第一次运行用程序生成的模拟行情，无需申请数据接口或准备配置文件。

```bash
git clone https://github.com/acelyb/junior-quant.git
cd junior-quant
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m jq_framework.examples.run_demo
```

以上命令适用于 Bash。已有检出和 Python 环境时，从仓库根目录执行最后两行即可。安装依赖可能需要联网，[示例](jq_framework/examples/run_demo.py)可以离线运行。

**怎样判断成功？** 终端会列出 20 个模拟标的中得分最高的 5 个，再打印两条策略信号。末尾应出现 `direction 取值合法` 和 `target_pos 在 [0, 1]`。即使策略输出 `hold` 也属正常，表示当前没有新的交易指令。合成示例只验证框架能否运行，不能据此判断盈利能力。

接下来可以[把目标名单从 5 只改到 3 只](docs/getting-started.md#3-只改一个条件)。看不懂输出时查[术语](docs/glossary.md)，遇到报错时查[排障表](docs/troubleshooting.md)。

## 框架设计

```mermaid
flowchart LR
    D["模拟日线"] --> F["比较同一天的多个标的"]
    F --> C["计算因子并合成分数"]
    C --> R["按分数选出前五名"]
    D --> S["观察一个标的的历史走势"]
    S --> T["策略给出方向和目标仓位"]
```

这两条路径可以独立运行。示例走到排名和信号就结束了。要计算实际持仓、费用和净值，还要让回测引擎按交易规则模拟成交。详见[整体数据流](docs/README.md#数据怎样流动)和[模块调用图](docs/README.md#模块如何调用)。

## 操作指南

| 你想做什么 | 先读哪里 | 需要准备什么 |
|---|---|---|
| 用历史数据检验选股效果 | [走步回测](skills/jq-backtest/SKILL.md) | 安装 `.[ml]`，用合成数据练习分段训练和测试 |
| 训练一个打分模型 | [模型训练](skills/jq-train-ml/SKILL.md) | 安装 `.[ml]`，在内存中验证标签、早停和列顺序 |
| 生成目标名单、核对旧仓 | [预测](skills/jq-predict/SKILL.md) | 先用基础安装运行静态权重示例 |
| 接入真实行情、冻结缓存 | [数据指南](skills/jq-update-data/SKILL.md) | 安装 `.[data]`，先检查[配置](#配置)和缓存位置 |
| 计算期货手数、检查组合 | [期货工具](#期货工具) | 先看命令帮助和输出路径 |
| 排查报错或运行测试 | [调试指南](skills/jq-debug/SKILL.md) | 核对解释器和所需的[安装选项](#安装选项) |

### 安装选项

[pyproject.toml](pyproject.toml) 定义基础依赖和可选组。表中的命令都安装框架，可在同一个环境中按需追加。多组选项可以合并，例如 `python -m pip install -e '.[data,ml,backtrader]'`。

| 使用场景 | 安装命令 |
|---|---|
| 合成数据示例、静态打分 | `python -m pip install -e .` |
| AKShare 行情预热 | `python -m pip install -e '.[data]'` |
| LightGBM 训练与 scikit-learn 对照 | `python -m pip install -e '.[ml]'` |
| 单标的回测适配层 | `python -m pip install -e '.[backtrader]'` |
| 使用 pytest | `python -m pip install -e '.[dev]'` |

使用清单维护环境时，[requirements.txt](requirements.txt) 对应基础依赖、`data` 和 `backtrader` 三部分，[requirements-ml.txt](requirements-ml.txt) 仅补充 `ml`。清单不安装框架本身，也不包含 `dev`。在新环境中使用清单时，先运行 `python -m pip install -r requirements.txt`，需要机器学习时再运行 `python -m pip install -r requirements-ml.txt`，最后从仓库根目录执行 `python -m pip install -e .`。

### 数据源附加依赖

以下包由特定模块直接导入，当前安装清单未单独声明。缺少时按实际用途补装。

| 用途 | 命令 | 使用条件 |
|---|---|---|
| [成分公告下载](scripts/fetch_constituent_notices.py)、部分基本面请求 | `python -m pip install requests` | 其他包可能已间接安装它 |
| [分析师一致预期](jq_framework/data/fetchers/fetcher_consensus.py) | `python -m pip install tushare` | 设置 `TUSHARE_TOKEN` 并核对接口权限 |
| [资金流适配器](jq_framework/data/fetchers/fetcher_fundflow.py) | 按来源安装 `efinance` 或 `tushare` | 还依赖仓库未提供的表结构模块，仅安装 SDK 无法运行该入口 |

安装后可用 `python -m pip check` 检查已声明依赖之间的冲突。遇到缺包或解释器不一致时，按[调试指南](skills/jq-debug/SKILL.md)定位。

## 配置

先查[配置指南](docs/configuration.md)确认入口读取的字段。演示程序使用内置参数。使用 [示例配置](configs/example.yaml) 运行每日组合或走步回测时，注意日期层级和整数缓冲名额。首次创建本地副本时，保留已有文件。

```bash
cp -n configs/example.yaml configs/local.yaml
export JQ_CONFIG=configs/local.yaml
python -c "from jq_framework.config.loader import find_config; print(find_config())"
```

[配置加载器](jq_framework/config/loader.py) 优先使用显式路径，其次使用指向已有文件的
`JQ_CONFIG`，再按市场查找，最终回落到示例配置。显式路径不存在会报错。
`configs/local.yaml` 需通过环境变量或 `--config` 指定。使用前检查缓存和输出目录。

### 期货工具

下列命令仅查看帮助。实际运行可能联网或写入文件。请显式指定 `--config` 并为每批报告选择新目录。

```bash
python scripts/futures_combination_signal.py --help
python scripts/futures_pipeline.py --help
python scripts/futures_factor_health.py --help
```

- [组合信号](scripts/futures_combination_signal.py) 将方向和预算换算为手数。使用示例时指定 `--strategy dual_ma_example`。自建连续行情下，先看[信号价和换算价的区别](docs/signals.md#期货日报和组合清单怎么看)。无行情缓存时也可运行[期货账户离线验收](docs/code-quality.md#期货账户端到端验收)。
- [流水线](scripts/futures_pipeline.py) 通过 `--stages` 选择数据预热、回测、健康卡和对账步骤，用 `--out-dir` 指定输出根目录。同一运行标签会复用子目录。
- [因子健康卡](scripts/futures_factor_health.py) 用留一法、残差和尾部相关性检查各项贡献。默认套件读取 `futures.factor_health.factors`。示例中列表为空，运行时会提示并退出，已有报告保持不变。有结果时，`--read-only` 只限制行情读写，仍需用 `--out` 指定新的 CSV 路径。

## 扩展接口

### 写一个因子

实现 [FactorBase](jq_framework/factors/base.py) 的 `calc`，只能使用截至计算日的数据。负向因子必须取负号，保持值越大排名越高。框架通过 `calc_cross_section` 在同一天比较这些值。[从 20 日涨幅开始](docs/extensions.md#写一个因子)。

### 写一个策略

实现 [StrategyBase](jq_framework/strategies/base.py) 的 `on_bar`，返回方向和目标仓位。调用方负责按日期截断行情。**不要保存跨 bar 状态**，分窗回测会重建策略实例。[用均线判断方向](docs/extensions.md#写一个策略)，再用[已知价格自检](docs/extensions.md#用一组已知价格检查结果)。

## 模块索引

| 设计说明 | 源码 |
|---|---|
| [配置与数据](docs/data.md) | [配置加载](jq_framework/config/) · [行情与缓存](jq_framework/data/fetchers/) |
| [评分与方向](docs/scoring.md) | [因子](jq_framework/factors/) · [策略](jq_framework/strategies/) |
| [模型存取与每日信号](docs/signals.md) | [信号](jq_framework/signals/) |
| [成交、费用与净值](docs/backtest.md) | [回测](jq_framework/backtest/) |
| [仓位与保证金](docs/risk.md) | [风控](jq_framework/risk/) · [组合](jq_framework/portfolio/) |

改动前按[分级验收](skills/jq-validation/SKILL.md)确定需要保留的基线与测试证据。

开发前按[代码质量指南](docs/code-quality.md)安装检查工具，提交前检查本次差异并运行相关测试。

按[开发工作流](skills/jq-workflow/SKILL.md)核对公开范围和验证结果。建分支与发布按 [jq-git](skills/jq-git/SKILL.md) 执行。提交标题使用 `类型(模块): 简短说明`，例如 `feat(factors): 增加因子注册接口`。关键实现变化时同步更新设计文档。大批量运行前按[内存预算](skills/jq-workflow/SKILL.md#内存预算与动态调整)检查可用量。

向 Agent 发送“全流程合入”即可授权提交、推送、创建或复用 PR、合入 `main` 并验收。涉及两个仓库时用“两仓全流程合入”。

## 数据源与许可

仓库不含行情数据。使用 [AKShare](https://github.com/akfamily/akshare) 等数据源时请遵守相应条款。代码采用 [AGPL-3.0](LICENSE)。
