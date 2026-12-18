# 第一次运行 · 从模拟行情到目标名单

这次练习要回答两个问题。程序能否在你的环境里运行？给它同一批模拟行情，改变持仓上限后，名单是否随之变化？安装依赖后可以断网完成。全程不需要行情账号或已有模型，不会提交订单。

## 1. 准备环境

以下命令适用于 Linux 或 macOS 的 Bash。从已有仓库根目录开始，运行 `ls` 应能看到 `jq_framework/`、`configs/` 和 `pyproject.toml`。还没有代码时先按[首页](../README.md#快速开始)克隆。已经完成首页安装的读者可以直接进入第 2 步。

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip check
```

Python 至少需要 3.10。安装可能访问软件源。最后一条应显示 `No broken requirements found.`。下次打开终端时，在同一目录运行 `source .venv/bin/activate` 即可。

## 2. 跑通示例

```bash
python -c 'import sys, jq_framework; print(sys.executable, jq_framework.__file__)'
python -m jq_framework.examples.run_demo
```

第一条应指向当前环境和这份代码。第二条的输出按四段阅读。

| 阶段 | 正常结果 | 能确认什么 |
|---|---|---|
| 因子计算 | 20 个模拟标的，每个 250 根日线 | 行情可供[因子](glossary.md#因子与截面)计算 |
| 组合打分 | 列出前 5 名 | 能按同一天的分数排序。分数不代表收益百分比 |
| 策略信号 | 两个策略分别给出方向和目标仓位 | `hold` 表示维持原状，`flat` 表示目标为空仓 |
| 契约自检 | `direction 取值合法` 和 `target_pos 在 [0, 1]` | 示例检查的方向和仓位在约定范围内 |

## 3. 只改一个条件

[演示程序](../jq_framework/examples/run_demo.py)在代码中指定因子和权重，不读取 YAML。下面显式加载[示例配置](../configs/example.yaml)，用同一天的行情先选 5 只，再选 3 只。复制整段到同一终端，修改只在内存里生效。

```bash
python - <<'PY'
from jq_framework.config.loader import load_config
from jq_framework.examples.run_demo import _synthetic_prices
from jq_framework.signals.daily_portfolio import run_daily_portfolio

config = load_config("configs/example.yaml")
settings = config["multifactor"]
settings["backtest"] = config["backtest"].copy()
settings["combine"] = "flat"
settings["select"]["turnover_buffer"] = 0
prices = _synthetic_prices(n_sym=20, n_days=250, seed=42)
day = prices["SYM00"]["date"].iloc[-1]

for count in (5, 3):
    settings["select"]["top_n"] = count
    result = run_daily_portfolio(
        config, price_dfs=prices, as_of=day, weighting="static",
        read_only=True, verbose=False,
    )
    print(result["as_of"], len(result["target"]), result["target"])
    assert len(result["target"]) == count
print(result["weight_status"]["next_open"])
PY
```

两行的日期应相同，数量依次为 5 和 3。末行的 `unknown_until_open` 表示下一交易日开盘能否成交仍未知。这次只生成了目标名单，退出后不会留下模型或日报。

## 4. 选择下一步

- 要理解名单为何变化，查[配置优先级](configuration.md)和[数据接口](data-contracts.md)。
- 要练习机器学习，先安装 `python -m pip install -e '.[ml]'`，再按[离线训练](../skills/jq-train-ml/SKILL.md)和[走步回测](../skills/jq-backtest/SKILL.md#纯离线示例)操作。两个示例各自造数和拟合，可以独立运行。
- 若结果与上表不符，从[第一次失败的位置](troubleshooting.md)开始查。
