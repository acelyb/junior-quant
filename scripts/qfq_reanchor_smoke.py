"""qfq_reanchor_smoke.py — fetcher qfq 接缝加固冒烟（离线，mock 网络层）。

覆盖面（对应 2026-10-23 加固的两处改动）：
  1. 标记回环：_record_anchor → _anchor_fresh 为真；无标记=陈旧；
     reanchor_days=0 关闭时恒真。
  2. 空重叠守卫：增量段与缓存零重叠 → 不盲拼，落全量重锚（文件被整段替换、
     标记已记录）。
  3. 正常增量（锚新、重叠一致）→ 合并追加，不记标记（增量不重置重锚时钟）。
  4. 重叠漂移（除权/基准变化）→ 落全量重锚。
  5. 重锚超期（标记 8 天前、内容仍新）→ 直接全量，不尝试增量。

全部走 get_stock_daily 真实路径，仅 mock _fetch_stock_daily_raw（按 start 参数
区分增量/全量调用）。临时缓存目录 + QUANT_SNAPSHOT_BARRIER=0，不碰 data/cache、
不产生快照。用法：python scripts/qfq_reanchor_smoke.py
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["QUANT_SNAPSHOT_BARRIER"] = "0"      # 冒烟不触发改写前快照屏障
# 临时目录落在仓库根下（复审 C-P2-3：原 mkdtemp 默认 /tmp，违反"修改只在本目录"
# 约束且崩溃残留无人清理）；atexit 兜底清理，断言失败也不留垃圾。
_TMP = tempfile.mkdtemp(prefix=".test_cache_qfq_smoke_", dir=str(ROOT))
_SNAPS = _TMP + "_snaps"
atexit.register(lambda: (shutil.rmtree(_TMP, ignore_errors=True),
                         shutil.rmtree(_SNAPS, ignore_errors=True)))
os.environ["QUANT_SNAPSHOTS_ROOT"] = _SNAPS    # 显式 freeze 也不污染 data/snapshots
os.environ["QUANT_CACHE_DIR"] = _TMP             # 隔离缓存目录，不碰 data/cache
sys.path.insert(0, str(ROOT))

import pandas as pd

from jq_framework.data.fetchers import fetcher

DATES = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=15)
SYM, START = "000001", "2020-01-01"              # 缓存键 start（全量调用标识）
KEY = f"stock_{SYM}_qfq_{START}"
PATH = Path(_TMP) / f"{KEY}.parquet"


def mk(sl: slice, mult: float = 1.0) -> pd.DataFrame:
    """按 DATES 全局位置构帧——同一日期在任何帧里 close 相同（mult 控制整体锚定）。"""
    n = sl.stop - sl.start
    # Phase 8 真实化：真实 A 股价格只有 2 位小数，复权换算必有 ~1e-4 舍入抖动；
    # 精确乘法夹具会让"容差过紧"类 bug（P0-2）永远测不出来。
    return pd.DataFrame({
        "date": DATES[sl],
        "open": [round(10.0 * mult, 2)] * n, "high": [round(10.0 * mult, 2)] * n,
        "low": [round(10.0 * mult, 2)] * n,
        "close": [round(10.0 * mult * (1 + 0.01 * (sl.start + i)), 2) for i in range(n)],
        "volume": [1_000_000.0] * n,
    })


def seed_cache(sl: slice, days_ago: float = 2.0, mult: float = 1.0) -> None:
    """写入缓存并回拨 mtime（越过 max_cache_days=1 的快路径）。"""
    fetcher._atomic_write_parquet(PATH, mk(sl, mult=mult))
    old = time.time() - days_ago * 86400
    os.utime(PATH, (old, old))


calls: list[str] = []
inc_resp: list[pd.DataFrame] = [mk(slice(3, 15))]
full_resp: list = [None]  # 非 None 时覆盖全量响应（测"全量返回修订数据"分支）


def mock_fetch(symbol, start, end, adjust):
    calls.append(start)
    if start == START:
        return full_resp[0] if full_resp[0] is not None else mk(slice(0, 15))
    return inc_resp[0]


fetcher._fetch_stock_daily_raw = mock_fetch


def reset(mark_anchor: float | None = None) -> None:
    """重置：清调用记录；mark_anchor=None 删标记，否则写入指定时刻。"""
    calls.clear()
    inc_resp[0] = mk(slice(3, 15))
    full_resp[0] = None
    mp = Path(_TMP) / fetcher._REANCHOR_FILE
    if mark_anchor is None:
        mp.unlink(missing_ok=True)
    else:
        fetcher._record_anchor(_TMP, KEY)
        ts = time.time() - mark_anchor
        times = fetcher._load_anchor_times(_TMP)
        times[KEY] = ts
        mp.write_text(__import__("json").dumps(times), encoding="utf-8")


# ---- 1. 标记回环 ----
reset()
assert not fetcher._anchor_fresh(_TMP, KEY, {}), "无标记应视为陈旧"
fetcher._record_anchor(_TMP, KEY)
assert fetcher._anchor_fresh(_TMP, KEY, {}), "刚记录的标记应为新"
assert fetcher._anchor_fresh(_TMP, KEY, {"reanchor_days": 0}), "reanchor_days=0 应恒真"
reset(mark_anchor=8 * 86400)
assert not fetcher._anchor_fresh(_TMP, KEY, {}), "8 天前标记应视为陈旧"
print("  [smoke] 标记回环 OK")

# ---- 2. 空重叠 → 全量重锚（不盲拼）----
reset()                       # 无标记 → 本就应全量；先补标记让增量路径可达再测空重叠
fetcher._record_anchor(_TMP, KEY)
seed_cache(slice(0, 10))
inc_resp[0] = mk(slice(11, 15))              # 与缓存 [0:10] 零重叠
df = fetcher.get_stock_daily(SYM, start=START)
assert START in calls, "零重叠必须落全量（锚定身份无从校验）"
assert len(df) == 15 and len(pd.read_parquet(PATH)) == 15, "文件应被全量整段替换"
assert fetcher._anchor_fresh(_TMP, KEY, {}), "全量完成应记录重锚标记"
print("  [smoke] 空重叠守卫 OK（落全量重锚）")

# ---- 3. 锚新 + 重叠一致 → 正常合并，不记标记 ----
reset()
fetcher._record_anchor(_TMP, KEY)            # 锚新
seed_cache(slice(0, 10))
ts_before = fetcher._load_anchor_times(_TMP)[KEY]
df = fetcher.get_stock_daily(SYM, start=START)
assert START not in calls and calls, "应走增量（一次网络调用）"
assert len(df) == 15, "增量合并应补齐到 15 行"
assert fetcher._load_anchor_times(_TMP)[KEY] == ts_before, "增量合并不得重置重锚时钟"
print("  [smoke] 正常增量合并 OK（标记时钟不动）")

# ---- 4. 重叠整体比例漂移 → 桥接后追加，不覆盖旧行 ----
reset()
fetcher._record_anchor(_TMP, KEY)
seed_cache(slice(0, 10))
inc_resp[0] = mk(slice(3, 15), mult=1.02)    # 重叠日 close 差 2% > 1e-6
df = fetcher.get_stock_daily(SYM, start=START)
assert START not in calls and calls, "稳定整体比例应桥接，不应盲目全量重拉"
assert len(df) == 15
assert abs(float(df["close"].iloc[-1]) - 11.63) < 0.011, "新段应保持最新数据源坐标（舍入容差）"
assert abs(float(df["close"].iloc[0]) - 10.2) < 0.011, "旧历史应转换到最新坐标（舍入容差）"
print("  [smoke] 重叠稳定比例桥接 OK（采用最新坐标，旧行不丢失）")

# ---- 4b. 重叠比例不稳定 → 拒绝桥接并全量重锚 ----
reset()
fetcher._record_anchor(_TMP, KEY)
seed_cache(slice(0, 10))
bad = mk(slice(3, 15), mult=1.02)
# 扰动后回到 2 位小数（复审 C-P2-3：真实源端价格不会出现 10.8171 这种值，
# 超精度夹具会把"容差 vs 舍入"类 bug 测失真）
bad.loc[bad.index[2], "close"] = round(float(bad.loc[bad.index[2], "close"]) * 1.01, 2)
inc_resp[0] = bad
df = fetcher.get_stock_daily(SYM, start=START)
assert START in calls, "比例不稳定必须落全量"
assert len(df) == 15
print("  [smoke] 重叠不稳定比例拒绝桥接 OK")

# ---- 5. 重锚超期 → 直接全量，不尝试增量 ----
reset(mark_anchor=8 * 86400)                 # 标记 8 天前（内容仍新）
seed_cache(slice(0, 10))
df = fetcher.get_stock_daily(SYM, start=START)
assert calls == [START], f"超期应直接全量（实际调用 {calls}）"
assert fetcher._anchor_fresh(_TMP, KEY, {}), "全量后标记应刷新"
print("  [smoke] 重锚周期强制 OK（超期直落全量）")

# ---- 6. 全量返回单 bar 修订 → 默认 raise 含对账命令；opt-in 接受 + 日志 ----
reset(mark_anchor=8 * 86400)                 # 超期 → 直落全量
seed_cache(slice(0, 15))
rev = mk(slice(0, 15))
rev.loc[rev.index[5], "close"] += 0.5        # 源修订单根历史 bar
full_resp[0] = rev
try:
    fetcher.get_stock_daily(SYM, start=START)
    raise AssertionError("单 bar 修订默认应拒绝")
except fetcher.DataFetchError as e:
    assert "cache_reconcile.py" in str(e), f"报错须含对账命令: {e}"
os.environ["QUANT_ACCEPT_REVISIONS"] = "1"
try:
    df = fetcher.get_stock_daily(SYM, start=START)
finally:
    os.environ.pop("QUANT_ACCEPT_REVISIONS")
assert len(df) == 15
assert (Path(_TMP) / fetcher._REVISION_FILE).exists(), "接受修订须写日志"
print("  [smoke] 全量修订默认拒绝+对账指引 / opt-in 接受+日志 OK")

print("\n== qfq 接缝加固冒烟 全部通过 ==")
