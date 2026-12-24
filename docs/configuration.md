# 配置指南 · 这次运行到底读了什么

可选的 `multifactor.indicator_snapshot` 绑定[只读财报快照](data.md#如何固定财报版本)。不设置时沿用原数据接口。

改配置前先认清入口。[演示程序](../jq_framework/examples/run_demo.py)直接构造模拟行情和因子。下面的文件查找顺序只适用于调用 [find_config](../jq_framework/config/loader.py) 的入口。

## 先确认文件

```mermaid
flowchart TD
    A{"传入配置路径了吗"} -->|是| B{"文件存在吗"}
    B -->|是| C["读取指定文件"]
    B -->|否| D["报 FileNotFoundError"]
    A -->|否| E{"JQ_CONFIG 指向已有文件吗"}
    E -->|是| F["读取环境变量指定的文件"]
    E -->|否| G["按市场和目录顺序查找"]
    G --> H{"找到候选文件了吗"}
    H -->|是| I["读取首个匹配项"]
    H -->|否| J["尝试 configs/example.yaml，仍缺失就报错"]
```

显式路径和 `JQ_CONFIG` 中的相对路径从框架仓库根目录解析。加载器读取一份完整的 YAML，不会合并多份文件。指定市场时只找对应的市场文件，最后仍可用示例。省略市场时，每个候选目录依次检查 `futures.yaml`、`stock.yaml` 和 `config.yaml`，再尝试根目录的 `config.yaml` 和示例。

新建本地副本时按[首页配置步骤](../README.md#配置)操作。`configs/local.yaml` 需要显式选择。下面同时显示自动选择和指定文件的结果，两个路径可以不同。

```bash
python - <<'PY'
from jq_framework.config.loader import find_config, load_config

path = find_config("configs/example.yaml")
print("自动选择", find_config())
print("指定文件", path)
config = load_config(path)
print("股票池", config["multifactor"]["universe"])
print("目标数量", config["multifactor"]["select"]["top_n"])
PY
```

## 示例配置中各字段影响什么

第二列取自 [configs/example.yaml](../configs/example.yaml)。这些值只描述示例文件。省略某个字段时，有的函数会提供缺省值，有的会直接报错。

| YAML 路径 | 示例值 | 如何使用 |
|---|---|---|
| `data.cache_dir` | `data/cache` | 股票取数的缓存目录。非空的 `QUANT_CACHE_DIR` 会覆盖它 |
| `data.fetch_workers` | `8` | 批量取数的线程数。先核对机器余量和数据源限流 |
| `stock.adjust` | `qfq` | 前复权标记。核对调用方实际传给取数函数的复权方式 |
| `multifactor.universe` | `csi300` | 股票池。走步函数的 `universe` 实参可覆盖它，每日组合优先用服务配置 |
| `multifactor.select.top_n` | `50` | 走步选股目标数量。每日组合优先用 `ml_serving.top_n` 中的正数 |
| `multifactor.select.turnover_buffer` | `0.2` | 示例保留的原值。带旧仓时先改为整数名额，见下文 |
| `multifactor.select.rebalance_days` | `1` | 常规调仓间隔。分池设置 `rebalance_by_universe` 优先 |
| `multifactor.walk_forward.weighting` | `static` | 合成方式。每日组合可由 `--weighting` 覆盖 |
| `daily_signal.output` | `reports/daily_signal.csv` | 每日组合命令只用它的父目录，写入 `daily_portfolio.txt` |
| `futures.contract` | `X0` | 连续合约来源。切换后要重新核对换月和价格口径 |

## 三个容易用错的地方

1. **日期放在哪一层。** 示例的日期在顶层 `backtest`。股票走步回测需要 `multifactor.backtest.start` 和 `end`。每日组合推算行情起点时也可能读取该层。参考[离线示例](getting-started.md#3-只改一个条件)在内存中复制。期货另读 `futures.start`。
2. **缓冲是名额。** [选股器](../jq_framework/factors/composite.py)用排名切片。传入旧仓列表（包括空列表）且分数非空时，非零小数会引发 `TypeError`。禁用缓冲就设为整数 `0`，保留一名缓冲就设为 `1`。有 `select.buffer_by_universe` 时先检查当前股票池的覆盖值。
3. **预测跨度、训练长度与调仓间隔分别生效。** `run_walk_forward` 的 `horizon` 缺省为 10，决定标签向后看多少条个股日线。`train_days` 缺省为 252，`test_days` 和 `step_days` 缺省均为 63。单层调仓看 `select`，开启[分层回测](backtest.md#为什么要分快慢层)后各层按 `layers` 中的周期独立计数。实际成交还取决于当日交易条件，见[窗口如何衔接](backtest.md#走步窗口如何衔接)。

## 运行前的最后检查

- 用真实数据前核对股票池、复权方式、起止日期、缓存目录和报告目录。冻结实验使用原始快照。出现缺失先查[缓存键](data.md#一份日线怎样进入缓存)。
- `QUANT_STRICT_CACHE=1` 约束取数。`--read-only` 的作用取决于入口，报告仍可能写入。为每次运行选择新输出位置。
- 如果要重现一次旧预测，还要确认[模型版本](signals.md#模型怎样交给预测端)和当时可见的成分、财报。
