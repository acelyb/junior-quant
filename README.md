# junior-quant

junior-quant 是面向 A 股与期货的 Python 研究框架。它提供数据读取、因子计算、策略信号和组合回测接口。用内置合成行情即可验证安装和自己的扩展。

[快速开始](#快速开始) · [框架设计](#框架设计) · [操作指南](#操作指南) · [配置](#配置) · [扩展接口](#扩展接口) · [开发约定](AGENTS.md)

## 快速开始

使用 Python 3.10 或更高版本，在独立环境中安装。

```bash
git clone https://github.com/acelyb/junior-quant.git
cd junior-quant
python -m pip install -e .
python -m jq_framework.examples.run_demo
```

[示例](jq_framework/examples/run_demo.py)自行生成行情，无需联网、凭据或本地配置。末尾应看到 `direction 取值合法` 和 `target_pos 在 [0, 1]`。后续命令均在仓库根目录运行。

## 框架设计

框架把行情获取和信号计算分开。同一套计算逻辑可以接收合成数据、历史切片或最新行情。根据研究问题选择入口。

```mermaid
flowchart TD
    D["按日期升序的日线"] -->|"多标的"| F["FactorBase · 每只标的计算一个值"]
    F --> C["同日截面处理与组合打分"]
    C --> R["按分数排名，生成目标组合"]
    D -->|"单标的"| S["StrategyBase · on_bar 读取历史行情"]
    S --> T["Signal · 方向和目标仓位"]
```

- **比较同一天的多个标的**　为 [FactorBase](jq_framework/factors/base.py) 实现 `calc`。框架通过 `calc_cross_section` 对齐本次传入的标的，并处理极端值和量纲差异。
- **判断一个标的的方向**　为 [StrategyBase](jq_framework/strategies/base.py) 实现 `on_bar`。调用方负责截断行情，策略返回交易意图，回测再根据执行规则计算持仓、费用和收益。

示例分别演示这两条路径。组合打分显示前五名，单标的策略独立读取日线。扩展代码见[因子与策略示例](#扩展接口)。

## 操作指南

| 任务 | 入口 | 准备工作 |
|---|---|---|
| 预检、预热和冻结缓存 | [数据指南](skills/jq-update-data/SKILL.md) | 联网取数先安装 `.[data]` |
| 训练和检查标签、早停 | [模型训练](skills/jq-train-ml/SKILL.md) | 安装 `.[ml]`，示例在内存中训练 |
| 核对走步窗口和样本外区间 | [走步回测](skills/jq-backtest/SKILL.md) | 合成示例使用 `.[ml]` |
| 计算目标组合、核对持仓 | [预测](skills/jq-predict/SKILL.md) | 先运行静态权重示例 |
| 排查导入或运行单测 | [调试指南](skills/jq-debug/SKILL.md) | 按受测模块安装依赖 |
| 修改代码和文档 | [开发工作流](skills/jq-workflow/SKILL.md) | 核对分支、公开范围和验证结果 |

### 安装选项

[pyproject.toml](pyproject.toml) 定义基础依赖和可选组。表中的命令都安装框架，可在同一个环境中按需追加。多组选项可以合并，例如 `python -m pip install -e '.[data,ml,backtrader]'`。

| 使用场景 | 安装命令 |
|---|---|
| 合成数据示例、静态打分 | `python -m pip install -e .` |
| AKShare 行情预热 | `python -m pip install -e '.[data]'` |
| LightGBM 训练与 scikit-learn 对照 | `python -m pip install -e '.[ml]'` |
| 单标的回测适配层 | `python -m pip install -e '.[backtrader]'` |
| 使用 pytest | `python -m pip install -e '.[dev]'` |

使用清单维护环境时，[requirements.txt](requirements.txt) 对应基础依赖、`data` 和 `backtrader` 三部分，[requirements-ml.txt](requirements-ml.txt) 仅补充 `ml`。清单不安装框架本身，也不包含 `dev`。

### 数据源附加依赖

以下包由特定模块直接导入，当前安装清单未单独声明。缺少时按实际用途补装。

| 用途 | 命令 | 使用条件 |
|---|---|---|
| [成分公告下载](scripts/fetch_constituent_notices.py)、部分基本面请求 | `python -m pip install requests` | 其他包可能已间接安装它 |
| [分析师一致预期](jq_framework/data/fetchers/fetcher_consensus.py) | `python -m pip install tushare` | 设置 `TUSHARE_TOKEN` 并核对接口权限 |
| [资金流适配器](jq_framework/data/fetchers/fetcher_fundflow.py) | 按来源安装 `efinance` 或 `tushare` | 还依赖仓库未提供的表结构模块，仅安装 SDK 无法运行该入口 |

安装后可用 `python -m pip check` 检查已声明依赖之间的冲突。遇到缺包或解释器不一致时，按[调试指南](skills/jq-debug/SKILL.md)定位。

## 配置

从 [示例配置](configs/example.yaml) 开始。首次创建本地副本时，保留已有文件。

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

- [组合信号](scripts/futures_combination_signal.py) 将方向和预算换算为手数。使用示例时指定 `--strategy dual_ma_example`。
- [流水线](scripts/futures_pipeline.py) 通过 `--stages` 选择数据预热、回测、健康卡和对账步骤，用 `--out-dir` 指定输出根目录。同一运行标签会复用子目录。
- [因子健康卡](scripts/futures_factor_health.py) 用留一法、残差和尾部相关性检查各项贡献。先配置 `futures.factor_health.factors`，示例中该列表为空。三个工具中仅此命令支持 `--read-only`，它限制行情读取，仍会写入 `--out` 指定的 CSV。

## 扩展接口

### 写一个因子

继承 [FactorBase](jq_framework/factors/base.py)，用截至当前时点的数据计算单个标量。样本不足时返回 `None`。框架按值越大越好排序，反向指标需在计算时调整符号。

```python
import pandas as pd

from jq_framework.factors.base import FactorBase


class MyFactor(FactorBase):
    """计算最近 20 个交易日的收盘价变化率。"""

    name = "my_factor"

    def calc(self, df: pd.DataFrame) -> float | None:
        """从升序日线计算变化率，历史不足时返回 None。"""
        if len(df) < 21:
            return None
        close = df["close"]
        return float(close.iloc[-1] / close.iloc[-21] - 1)
```

把类放进可导入的模块，再将对应项加入本地配置的 `multifactor.factors`。可参考[示例因子](jq_framework/factors/examples/demo_factors.py)。

```yaml
multifactor:
  factors:
    my_factor:
      module: "my_package.my_factor"
      class: "MyFactor"
      family: "trend"
      weight: 1.0
```

### 写一个策略

继承 [StrategyBase](jq_framework/strategies/base.py)，在 `on_bar` 中返回 `Signal`。
分窗回测会重建实例，计算时从传入的历史行情恢复所需信息。完整示例见[教学策略](jq_framework/strategies/examples/demo_strategies.py)。

```python
import pandas as pd

from jq_framework.strategies.base import Signal, StrategyBase


class MyStrategy(StrategyBase):
    """演示如何从当前行情生成信号。"""

    default_params = {"window": 20}

    def on_bar(self, bars: pd.DataFrame) -> Signal:
        """按最新收盘价与均线的关系给出目标仓位。"""
        window = self.params["window"]
        if len(bars) < window:
            return Signal(direction="hold")
        close = bars["close"].tail(window)
        price = float(close.iloc[-1])
        if price > close.mean():
            return Signal(direction="long", target_pos=1.0, price=price)
        return Signal(direction="flat", price=price)
```

## 模块索引

| 模块 | 用途 |
|---|---|
| [数据](jq_framework/data/fetchers/) | 行情、成分、基本面、期货连续合约与换月复权 |
| [因子](jq_framework/factors/) · [策略](jq_framework/strategies/) | 截面处理、合成与策略适配 |
| [回测](jq_framework/backtest/) | 单标的、组合与分窗回放 |
| [风控](jq_framework/risk/) · [组合](jq_framework/portfolio/) | 风险预算、手数和保证金 |
| [信号](jq_framework/signals/) | 生成目标组合和每日信号 |

## 数据源与许可

仓库不含行情数据。使用 [AKShare](https://github.com/akfamily/akshare) 等数据源时请遵守相应条款。代码采用 [AGPL-3.0](LICENSE)。
