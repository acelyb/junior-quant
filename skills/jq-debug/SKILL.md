---
name: jq-debug
description: 在 junior-quant 中复现报错、排查配置或缓存错位、模型训练失败、预测与回测差异，并运行相关 unittest 回归测试。
---

# 定位问题

先按[常见故障](../../docs/troubleshooting.md)区分环境、配置、数据和执行问题。

从仓库根目录复现用户命令。记录解释器、当前提交、配置文件路径、日期区间、输入快照、首个异常和退出码。输出诊断时省略密钥和完整配置内容。

```bash
python -c 'import sys, jq_framework; print(sys.executable, jq_framework.__file__)'
python -m jq_framework.examples.run_demo
```

合成示例可离线检查导入、因子和策略接口。若导入位置指向另一份检出，在当前环境运行 `python -m pip install -e .`。数据或 ML 依赖按需安装对应的 `data` 或 `ml` 可选组，命令见[安装选项](../../README.md#安装选项)。

若示例通过但某个工具报 `ModuleNotFoundError`，先用 `python -m pip --version` 核对解释器环境，再检查对应的[数据源附加依赖](../../README.md#数据源附加依赖)。例如，公告下载使用 `requests`，可用 `python -m pip show requests` 确认安装位置。

| 症状 | 优先核对 | 定向复现 |
|---|---|---|
| 缺行情或日期落后 | 配置路径、缓存目录、复权类型、日线键的起点、成分覆盖 | `python scripts/preflight.py --config configs/example.yaml --start 2019-01-01` |
| 无模型或分数为空 | 标签成熟时间、分窗样本数、早停、模型特征列顺序 | `python -m unittest -v tests.test_ml_training_contract tests.test_ml_model_store` |
| 历史预测随未来行情变化 | 截断日、训练截止日、逐股末日 | `python -m unittest -v tests.test_daily_portfolio_asof` |
| 目标股、权重或调仓日不同 | 同一模型、当期成分、旧持仓、委托与成交日期 | `python -m unittest -v tests.test_daily_portfolio_contract tests.test_stock_rebalance_calendar` |

需要断点时执行 `python -m pdb -m unittest tests.test_daily_portfolio_asof`，用 `b 文件:行号` 定位，再用 `c` 继续。修复后重跑原失败用例及相邻模块测试。全量检查使用 `python -m unittest discover -s tests -t . -q`。报告实际运行的用例、首个失败位置和剩余未验证项。

## 复现 PR 检查

按[代码质量指南](../../docs/code-quality.md)核对开发环境，先复现失败的检查，再运行相关单测。pytest 也会收集现有 unittest 用例。排查覆盖率变化时先核对测试范围和统计的源码目录。

## 股票因子缺值

按[因子计算说明](../../docs/scoring.md#缺值和计算失败怎么区分)分别复现逐点计算、向量化和截面排名。确认只读设置已传到延迟取数入口。用 `python -m unittest tests.test_stock_factor_inputs` 验证异常传递和空行情处理。

## 历史信号对账

检查训练到成交的整条路径时，先跑[股票模型端到端验收](../../docs/code-quality.md#股票模型端到端验收)。它使用临时模型和合成行情，可以离线定位训练、预测、成交和净值之间的差异。

按[历史信号对账](../../docs/signals.md#如何核对历史信号)先核对名单，再分别比较委托和开盘后持仓。差额为 `null` 时先找缺失记录。用 `python -m unittest tests.test_signal_evidence tests.test_ml_signal_audit` 验证日期匹配和权重比较。
