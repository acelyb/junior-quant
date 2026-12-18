# 扩展接口 · 写一个因子和一个策略

[快速开始](../README.md#快速开始) · [配置](../README.md#配置) · [因子和策略的内部设计](scoring.md)

想给多只股票打分，先看[因子示例](#写一个因子)。想根据单个标的的历史行情判断方向，先看[策略示例](#写一个策略)。两个示例可以独立使用。

## 写一个因子

继承 [FactorBase](../jq_framework/factors/base.py)，用截至当前时点的数据计算单个标量。样本不足时返回 `None`。框架按值越大越好排序，负向因子必须取负号。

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

把类放进可导入的模块，再将对应项加入本地配置的 `multifactor.factors`。可参考[示例因子](../jq_framework/factors/examples/demo_factors.py)。

```yaml
multifactor:
  factors:
    my_factor:
      module: "my_package.my_factor"
      class: "MyFactor"
      family: "trend"
      weight: 1.0
```

## 写一个策略

继承 [StrategyBase](../jq_framework/strategies/base.py)，在 `on_bar` 中返回 `Signal`。
**不要保存跨 bar 状态**（两次行情更新之间的实例状态）。分窗回测会重建实例，计算时从传入的历史行情恢复所需信息。完整示例见[教学策略](../jq_framework/strategies/examples/demo_strategies.py)。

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

## 用一组已知价格检查结果

把上面两个类和下面的代码依次放在同一 Python 会话中运行。收盘价从 100 涨到 120，20 个交易日的涨幅应为 20%，最后一天的价格也高于最近 20 日的均价。

```python
bars = pd.DataFrame({"close": range(100, 121)})
factor = MyFactor()
strategy = MyStrategy()
print(f"{factor.calc(bars):.1%}")
print(strategy.on_bar(bars).direction)
```

应依次输出 `20.0%` 和 `long`。再把 `bars` 换成 `bars.head(10)`，这时历史长度不足，`factor.calc` 返回 `None`，策略返回 `hold`。检查缺值时直接打印返回值，省去百分比格式化。

示例只用了收盘价。接入回测还要准备带日期的完整行情，确保每个时点只读取当时已知的数据。核对下单与成交见[回测与执行](backtest.md)。
