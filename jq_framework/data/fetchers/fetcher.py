"""
数据层：akshare 拉取 A 股 / 期货日线数据 + parquet 本地缓存。

设计原则：
- 对外只暴露 get_stock_daily / get_futures_daily 两个函数，返回统一的 DataFrame
- 统一列名：date(datetime) / open / high / low / close / volume
- 本地 parquet 缓存，超过有效期则重新拉取（避免每次跑都打 akshare）
- akshare 是外部网络依赖，可能失败/变慢，所有调用都做了容错
- 全局 socket 超时（2026-10-15）：akshare 内部 requests 不传 timeout，对端静默掉线时
  read() 永久阻塞且不抛异常——所有 except 兜底都会因"异常永不发生"而成为死代码。
  进程级默认超时保证失败必抛、兜底必达。
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent import futures
import json
import logging
import os
import socket
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# 数据快照层（P1-4）：改写前屏障 + 严格 cache-only。包上下文缺失（本文件被直接执行）时
# 退化为同目录导入，仅 __main__ 自测路径受影响。
try:
    from jq_framework.data.fetchers import snapshot as _snapshot
except ImportError:  # pragma: no cover - 直接执行本文件时
    from snapshot import _snapshot  # type: ignore

# 死连接兜底（2026-10-15 挂死事故：成分股 TTL 刷新打 csindex，对端静默掉线，
# 无超时的读阻塞把串行回测卡死 1h+，新浪→东财→陈旧缓存三层兜底全部未触发）。
# socket.timeout ⊂ OSError ⊂ Exception：设默认超时后，任何取数调用（含 akshare 内部
# 发起的）在 60s 内必抛异常 → 既有 except 链恢复生效。仅影响失败路径，成功路径行为
# 与数值逐字不变。walk_forward 必 import 本模块，故所有回测进程自动获得该保护。
socket.setdefaulttimeout(60)
_LOGGER = logging.getLogger(__name__)

# akshare import 放在函数内部，避免没装依赖时 import 整个包就崩
# 这样也能让 fetcher 在缺包时给出清晰提示


class DataFetchError(Exception):
    """数据拉取失败"""


def _load_config() -> dict:
    """加载 config.yaml 中的 data 段。

    环境变量覆盖：若 QUANT_CACHE_DIR 非空，覆盖 data.cache_dir（不影响其他字段）。
    可用于隔离不同日期范围的缓存，或将读取目录固定为指定快照。
    QUANT_STRICT_CACHE=1 → strict_cache=True（严格 cache-only：命中即读、未命中 fail-loud
    报错，绝不拉网绝不写；钉住快照运行用，见 data/fetchers/snapshot.py）。
    """
    from jq_framework.config.loader import REPO_ROOT, load_config
    cfg = load_config().get("data", {})
    env_cache = os.environ.get("QUANT_CACHE_DIR")
    if env_cache:
        cfg["cache_dir"] = env_cache
    if os.environ.get("QUANT_STRICT_CACHE") == "1":
        cfg["strict_cache"] = True
    return cfg


def _cache_path(cache_dir: str, key: str) -> Path:
    root = Path(__file__).resolve().parents[3]
    return root / cache_dir / f"{key}.parquet"


def _is_raw_stock_cache(path: Path) -> bool:
    """是否为 A 股未复权日线缓存键（stock_<6位代码>__<start>）。"""
    name = Path(path).name
    if not (name.startswith("stock_") and "__" in name):
        return False
    symbol = name[len("stock_"):].split("__", 1)[0]
    return len(symbol) == 6 and symbol.isdigit()


def _assert_raw_append_only(path: Path, df: pd.DataFrame) -> None:
    """保护原始日线：已有日期的值不能被更新、删除或回填到旧日期之前。

    原始行情是 qfq/hfq 的独立基准。数据源若修订历史，直接覆盖会让后续复权
    重叠校验把数据修订误判成复权重锚，进而污染整条缓存链；宁可 fail-loud，
    也不静默改写原始历史。
    """
    if not _is_raw_stock_cache(path) or not path.exists():
        return
    old = pd.read_parquet(path)
    if old.empty:
        return
    if "date" not in old.columns or "date" not in df.columns:
        raise DataFetchError(f"原始缓存缺少 date 列，拒绝写入: {path.name}")
    old = old.copy()
    new = df.copy()
    old["date"] = pd.to_datetime(old["date"])
    new["date"] = pd.to_datetime(new["date"])
    if old["date"].duplicated().any() or new["date"].duplicated().any():
        raise DataFetchError(f"原始缓存存在重复日期，拒绝写入: {path.name}")
    old_dates = set(old["date"])
    new_dates = set(new["date"])
    if not old_dates.issubset(new_dates):
        raise DataFetchError(f"原始缓存写入会删除历史日期，拒绝覆盖: {path.name}")
    old_max = max(old_dates)
    if any(d < old_max and d not in old_dates for d in new_dates):
        raise DataFetchError(f"原始缓存写入会回填旧日期，拒绝覆盖: {path.name}")
    cols = [c for c in old.columns if c != "date"]
    if not set(cols).issubset(new.columns):
        raise DataFetchError(f"原始缓存写入会删除历史列，拒绝覆盖: {path.name}")
    common = sorted(old_dates)
    old_cmp = old.set_index("date").loc[common, cols].sort_index(axis=1)
    new_cmp = new.set_index("date").loc[common, cols].sort_index(axis=1)
    try:
        pd.testing.assert_frame_equal(old_cmp, new_cmp, check_dtype=False,
                                      check_exact=False, rtol=1e-12, atol=1e-12)
    except AssertionError as exc:
        raise DataFetchError(
            f"原始缓存已有日期的值发生变化，拒绝覆盖: {path.name}; {exc}") from exc


def _cache_version(info: os.stat_result) -> bytes:
    """检查时间只对同一文件版本生效，硬链接数量变化不影响版本。"""
    return (
        f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
    ).encode("ascii")


def _check_path(path: Path) -> Path:
    return path.parent / ".checked" / f"{path.name}.ttl"


def _mark_checked(path: Path) -> None:
    """原子发布检查时间，避免直接改写快照共享的行情或旧标记。"""
    marker = _check_path(path)
    try:
        version = _cache_version(path.stat())
        marker.parent.mkdir(exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=marker.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(version)
            os.replace(tmp, marker)
        finally:
            Path(tmp).unlink(missing_ok=True)
    except OSError as exc:
        # 空增量时仍返回有效缓存，不能因标记失败转入全量重拉。
        _LOGGER.warning("无法记录缓存检查时间 %s: %s", path.name, exc)


def _need_refresh(path: Path, max_cache_days: int) -> bool:
    """行情及其同版检查记录均超过有效期时才请求刷新。"""
    try:
        info = path.stat()
    except FileNotFoundError:
        return True
    now = datetime.now()
    ttl = timedelta(days=max_cache_days)
    if now - datetime.fromtimestamp(info.st_mtime) <= ttl:
        return False
    try:
        with _check_path(path).open("rb") as stream:
            if stream.read(128) != _cache_version(info):
                return True
            checked = os.fstat(stream.fileno()).st_mtime
    except OSError:
        return True
    return now - datetime.fromtimestamp(checked) > ttl


def _need_full_refresh(path: Path, full_refresh_days: int) -> bool:
    """是否需要强制全量重拉（兜底复权历史修正）。基于文件内容最后日期到今天的天数。"""
    if not path.exists():
        return True
    try:
        df = pd.read_parquet(path)
        if df.empty:
            return True
        last = pd.Timestamp(df["date"].iloc[-1])
        return (datetime.now() - last.to_pydatetime()) > timedelta(days=full_refresh_days)
    except Exception:
        return True


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    """原子写 parquet：写临时文件 → os.replace 原子替换（POSIX/Windows 同卷均原子）。

    防场景级进程并行 read_only 回退时，多 worker 同时缺同一文件并发写产生半截损坏 parquet
    （硬约束：线程安全）。写完后另一并发 reader 若拿到旧/新完整版本皆可读，绝不读到半截。

    P1-4 改写前屏障（2026-10-21）：本函数是全部缓存写入的唯一咽喉，入口处先执行
    snapshot.freeze_barrier——每天第一次内容改写前，把当前缓存状态冻结为不可变快照
    （硬链接写时复制；当日幂等；QUANT_SNAPSHOT_BARRIER=0 可紧急关闭）。

    原始键写入护栏（2026-10-29）：本函数同时是"原始数据只读"约定的强制点——生产消费
    模块（回测/因子/信号/训练）写 adjust="" 键会在此直接抛错，见 _assert_raw_write_allowed。
    """
    _assert_raw_write_allowed(path)
    _assert_raw_append_only(path, df)
    _snapshot.freeze_barrier(path.parent)
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".parquet", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            df.to_parquet(f)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


_REANCHOR_FILE = ".reanchor_times.json"
_BRIDGE_FILE = ".adjustment_bridges.json"
_REVISION_FILE = ".revisions.json"

# 原始（未复权）行情写入护栏（2026-10-29）：adjust="" 的缓存键（stock_{sym}__{start}）
# 是全部复权数据的对照基准，也是"原始数据只读"这一长期约定的落点。它一旦被非数据层
# 代码改写，增量更新的重叠校验会把"值被换过"误判成"除权重定锚"，进而触发全量重拉并
# 重定基准——污染会沿键传播。
#
# 判定采用**白名单**（默认拒绝）：只有数据层自身（data/fetchers/）与显式声明需要原始价
# 的校验脚本（verifications/）可以写原始键，其余一律拒绝。
#
# 仅允许指定目录下的调用者写入原始行情，防止新脚本意外覆盖对照数据。
# 直接运行脚本时模块名为 __main__，因此按栈帧中的 __file__ 判断来源。
# 无 __file__ 的栈帧（交互式 exec/REPL）按允许处理——那是人工操作，不是自动化链路。
_RAW_WRITE_ALLOW_PATHS = ("/data/fetchers/", "/verifications/")


def _assert_raw_write_allowed(path) -> None:
    """原始键写入护栏：仅数据层与显式校验脚本可写 adjust="" 缓存（白名单）。"""
    path = Path(path)
    name = path.name
    # 原始键文件名形如 stock_000089__2015-01-01.parquet（adjust 为空 → 双下划线）
    if not (name.startswith("stock_") and "__" in name):
        return
    sym = name[len("stock_"):].split("__", 1)[0]
    if not (len(sym) == 6 and sym.isdigit()):
        return
    import inspect as _inspect
    frame = _inspect.currentframe()
    try:
        frame = frame.f_back if frame is not None else None
        while frame is not None:
            raw_file = frame.f_globals.get("__file__")
            if raw_file:
                f = str(raw_file).replace("\\", "/")
                if any(a in f for a in _RAW_WRITE_ALLOW_PATHS):
                    return          # 白名单命中，放行
                raise RuntimeError(
                    f"禁止从 {f} 写入原始（未复权）行情缓存 {name}。"
                    f"原始数据是复权数据的对照基准，且增量更新依赖其内容不变——"
                    f"被改写会让重叠校验误判为除权重定锚，污染沿键传播。"
                    f"训练/回测/信号一律用 adjust='qfq'；确需原始价请用独立的缓存目录"
                    f"（如 cache_cgo）或带 adjust='' 的独立直取函数。"
                    f"（白名单：data/fetchers/、verifications/——确需在此处写原始价请"
                    f"使用独立缓存目录，不要共用 data/cache 的原始键）")
            frame = frame.f_back
        return                      # 栈上无 __file__（交互式），放行
    finally:
        del frame


def _load_anchor_times(cache_dir: str) -> dict:
    """读全量重锚时间标记（{缓存键: epoch 秒}）。缺失/损坏按空处理。"""
    root = Path(__file__).resolve().parents[3]
    try:
        return json.loads((root / cache_dir / _REANCHOR_FILE).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _record_anchor(cache_dir: str, key: str) -> None:
    """记录一次全量重锚完成时刻（tmp+rename 原子写）。

    并发读改写丢更新最坏后果=个别键下周期多一次全量重拉，无正确性影响，不设锁。

    best-effort（2026-10-29 修）：本函数只写重锚时间标记，标记缺失/写失败的后果
    仅是下周期多一次全量重拉（幂等自愈，见 _anchor_fresh），绝不影响已经落盘的行情
    数据本身。原先临时文件名固定为 .reanchor_times.tmp，并发线程 A 写入后 B 抢先
    rename 走，A 再 os.replace 即 ENOENT → 异常冒泡到 get_batch_daily 被记成"该股
    拉取失败"从训练池剔除（2026-10-27 丢失 25 只 / 10-29 丢失 23 只，而数据其实
    已正确落盘）。改用 mkstemp 唯一临时名 + 吞掉 OSError：标记尽力而为，数据正确性
    不受影响。
    """
    root = Path(__file__).resolve().parents[3]
    p = root / cache_dir / _REANCHOR_FILE
    times = _load_anchor_times(cache_dir)
    times[key] = time.time()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        import tempfile
        fd, tmp = tempfile.mkstemp(suffix=".tmp", dir=str(p.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(json.dumps(times))
            os.replace(tmp, p)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except OSError:
        # 并发竞争（临时文件被另一线程 rename 走 / 目录瞬时不可写）：
        # 仅丢失本次标记 → 下周期多一次全量重锚，幂等自愈
        pass


def _anchor_fresh(cache_dir: str, key: str, cfg: dict) -> bool:
    """上次全量重锚是否足够新（qfq 接缝加固，2026-10-23）。

    新浪源在除权后的数天窗口内会返回"历史段旧锚 + 新行新锚"的内部不一致序列，
    增量路径的 10 日重叠校验只比对重叠区（旧锚两侧一致），结构性看不见增量段
    内部的锚切换，拼接后可能产生虚假收益。距上次
    全量重拉超过 data.reanchor_days（默认 7 天）则放弃增量、强制全量重锚——
    任何漏网接缝的存活期上界 = 一个重锚周期。标记仅在全量路径完成时记录
    （增量合并不记——增量恰是风险操作）。标记缺失=按陈旧处理：存量文件首次
    访问触发一次全量重锚，幂等自愈。reanchor_days<=0 关闭（回到加固前行为）。
    """
    days = float(cfg.get("reanchor_days", 7))
    if days <= 0:
        return True
    t = _load_anchor_times(cache_dir).get(key)
    return t is not None and (time.time() - float(t)) < days * 86400.0


def _bridge_adjusted_increment(cached: pd.DataFrame,
                               incoming: pd.DataFrame,
                               adjust: str,
                               min_overlap: int = 5,
                               tolerance: float = 1e-4
                               ) -> tuple[pd.DataFrame | None, dict | None]:
    """把旧复权历史桥接到新 qfq/hfq 数据源坐标后追加。

    数据源可能无法再返回很久以前的行情，或因最新除权导致历史复权基准整体变化。
    当重叠区的 ``old_close/new_close`` 是稳定乘数时，只缩放 cached 旧历史的 OHLC，
    让最新数据源的复权坐标成为当前坐标，再由 ``_append_daily_increment`` 负责只追加
    incoming 的新日期。原始未复权数据不允许进入此路径；比例不稳定或无重叠时返回 None，
    禁止猜测。
    """
    if adjust not in ("qfq", "hfq") or cached is None or cached.empty \
            or incoming is None or incoming.empty:
        return None, None
    if "date" not in cached.columns or "date" not in incoming.columns \
            or "close" not in cached.columns or "close" not in incoming.columns:
        return None, None
    old = cached.copy()
    inc = incoming.copy()
    old["date"] = pd.to_datetime(old["date"])
    inc["date"] = pd.to_datetime(inc["date"])
    if old["date"].duplicated().any() or inc["date"].duplicated().any():
        return None, None
    common = sorted(set(old["date"]) & set(inc["date"]))
    if len(common) < min_overlap:
        return None, None
    old_close = pd.to_numeric(old.set_index("date").loc[common, "close"], errors="coerce")
    new_close = pd.to_numeric(inc.set_index("date").loc[common, "close"], errors="coerce")
    valid = old_close.notna() & new_close.notna() & (old_close.abs() > 1e-12) \
        & (new_close.abs() > 1e-12)
    if int(valid.sum()) < min_overlap:
        return None, None
    ratios = (old_close[valid] / new_close[valid]).astype(float)
    # 比例估计用聚合和而非中位数：低价股单根舍入偏差可达 ~2.5e-3，中位数
    # 自身带同量级偏差会使 rel_err 翻倍误杀；聚合和让舍入误差相互抵消。
    bridge = float(old_close[valid].sum() / new_close[valid].sum())
    if not pd.notna(bridge) or bridge <= 0:
        return None, None
    rel_err = (ratios / bridge - 1.0).abs()
    # 比例稳定门按价格感知容差（P0-2）：old 与 new 各自带半分钱（0.005）舍入
    # 误差，相对抖动上界 = 0.005/old + 0.005/new（2 元股合计 ~5e-3），固定
    # 1e-4 会误杀真实重锚。0.006 = 半分钱 + 余量；tolerance 作为下限保留。
    allowed = (0.006 / old_close[valid].abs()
               + 0.006 / new_close[valid].abs()).clip(lower=tolerance)
    if bool((rel_err > allowed).any()):
        return None, None

    # 比例变化须超过两端舍入误差，否则单根一分钱的纠错也会重算整段孤本。
    if not (abs(bridge - 1.0) > allowed).any():
        return None, None
    price_cols = ["open", "high", "low", "close"]
    other_cols = old.columns.difference(["date", *price_cols])
    if not set(other_cols).issubset(inc.columns):
        return None, None
    try:
        pd.testing.assert_frame_equal(
            old.set_index("date").loc[common, other_cols],
            inc.set_index("date").loc[common, other_cols], check_dtype=False, check_exact=True)
    except AssertionError:
        return None, None

    # old/new = bridge，故把旧历史乘以 1/bridge 转到最新数据源坐标。
    # 只缩放 OHLC（复审 C-P2-6 核实）：amount 是源端原始成交额（真实货币，
    # 非 close×volume 推算），不随复权坐标变化——保留旧 amount 是正确语义；
    # volume 同理不缩放（上面已要求重叠区逐位一致）。
    scaled_old = old.copy()
    price_cols = [c for c in ("open", "high", "low", "close") if c in scaled_old.columns]
    for col in price_cols:
        scaled_old[col] = pd.to_numeric(scaled_old[col], errors="coerce") / bridge
    # 复验容差与舍入现实匹配（P0-2 修复）：old/bridge 与 new 各自带半分钱
    # 舍入误差，合计上界 ≈0.005*s+0.005≈0.01；atol=0.012 留余量，rtol=1e-4
    # 覆盖高价股。真实污染（分红幅度 ~1e-2 相对）仍远大于此门。
    merged, reason = _append_daily_increment(scaled_old, inc,
                                             rtol=tolerance, atol=0.012,
                                             price_cols_only=True)
    if merged is None:
        return None, None
    # 重叠段已经验证，保留源端实际精度；仅源端缺失的历史沿用换算值。
    merged = pd.concat([scaled_old[~scaled_old["date"].isin(inc["date"])], inc],
                       ignore_index=True).sort_values("date").reset_index(drop=True)
    meta = {
        "adjust": adjust,
        "bridge_old_over_new": bridge,
        "old_to_source_scale": 1.0 / bridge,
        "overlap_start": str(common[0].date()),
        "overlap_end": str(common[-1].date()),
        "overlap_n": int(valid.sum()),
        "max_relative_error": float(rel_err.max()),
        "method": "stable_overlap_ratio_old_to_latest_source",
        "reason": "latest_source_coordinate_is_authoritative",
    }
    return merged, meta


def _record_bridge(cache_dir: str, key: str, meta: dict) -> None:
    """记录桥接参数；元数据失败不影响行情文件，但会打印警告。持锁防并发丢更新。"""
    root = Path(__file__).resolve().parents[3]
    path = root / cache_dir / _BRIDGE_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _snapshot._flock(path.with_name(path.name + ".lock")):
            records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            if not isinstance(records, dict):
                records = {}
            records[key] = {**meta, "recorded_at": datetime.now().isoformat()}
            import tempfile
            fd, tmp = tempfile.mkstemp(suffix=".tmp", dir=str(path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(records, f, ensure_ascii=False, indent=2)
                os.replace(tmp, path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
    except Exception as exc:
        print(f"[WARN] 复权桥接元数据写入失败 {key}: {exc}", flush=True)


def _revisions_allowed(cfg: dict, futures: bool = False) -> bool:
    """T3 源修订接受开关（修复计划 Phase 1.3）。

    默认拒绝（保守，保护孤本）。期货结算价 provisional→final 修订高频且方向
    明确，单独默认开启（data.accept_source_revisions_futures，默认 True）；
    其余路径需显式 data.accept_source_revisions=true 或 QUANT_ACCEPT_REVISIONS=1。
    每次接受修订前调用方须快照（snapshot.freeze），保证可回滚。
    """
    if os.environ.get("QUANT_ACCEPT_REVISIONS") == "1":
        return True
    if futures:
        return bool(cfg.get("accept_source_revisions_futures", True))
    return bool(cfg.get("accept_source_revisions", False))


def _record_revisions(cache_dir: str, key: str, revisions: dict) -> None:
    """记录源修订（old→new）审计日志，按 key 累积历史；与 _record_bridge 同范式。

    这是 .revisions.json 的写入方；读取方为 scripts/cache_reconcile.py --list-revisions。
    读-改-写全程持文件锁（复审 A-P1-3）：期货批量 8 线程并发 T3 接受时，无锁
    append 会互相覆盖丢审计条目（实测 16 并发仅 2 存活）。mkstemp+replace 只防
    半截文件，不防丢更新；修订日志是 T3 默认接受的审计前提，丢失不可自愈。
    """
    root = Path(__file__).resolve().parents[3]
    path = root / cache_dir / _REVISION_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _snapshot._flock(path.with_name(path.name + ".lock")):
            records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            if not isinstance(records, dict):
                records = {}
            entry = {"revisions": revisions, "recorded_at": datetime.now().isoformat()}
            records.setdefault(key, []).append(entry)
            import tempfile
            fd, tmp = tempfile.mkstemp(suffix=".tmp", dir=str(path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(records, f, ensure_ascii=False, indent=2, default=str)
                os.replace(tmp, path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise
    except Exception as exc:
        print(f"[WARN] 源修订日志写入失败 {key}: {exc}", flush=True)


def _accept_source_revisions(cached: pd.DataFrame, incoming: pd.DataFrame,
                             key: str, cache_dir: str,
                             ) -> tuple[pd.DataFrame | None, dict | None]:
    """T3：重叠区个别值变化视为源纠错，接受 incoming 值并留审计痕。

    规则：cached 独有日期（孤本历史）永远保留；重叠日期取 incoming（源修订后
    新值更正确）；incoming 独有日期追加（含更早历史扩展）。调用前内部强制快照。
    返回 ``(merged, revisions)``；无法安全合并（空/缺列/重复日期）返回 (None, None)。
    revisions 形如 {date: {col: [old, new]}}。

    审计日志由**调用方在写盘成功后**落（复审 C-P1-2）：本函数只计算不写日志，
    否则写盘失败（如 raw 内容护栏拒绝）时日志会声称接受了实际未落盘的修订。
    分钟 bar 的键用完整时间戳（复审 A-P2-1）：按 str(d.date()) 键控会让同日
    多根被修订 bar 互相覆盖，审计只剩最后一根。
    """
    if cached is None or cached.empty or incoming is None or incoming.empty:
        return None, None
    if "date" not in cached.columns or "date" not in incoming.columns:
        return None, None
    old = cached.copy()
    inc = incoming.copy()
    old["date"] = pd.to_datetime(old["date"])
    inc["date"] = pd.to_datetime(inc["date"])
    if old["date"].duplicated().any() or inc["date"].duplicated().any():
        return None, None
    if set(old.columns) - {"date"} - set(inc.columns):
        return None, None
    common = sorted(set(old["date"]) & set(inc["date"]))
    if not common:
        return None, None
    revisions: dict = {}
    if common:
        cols = [c for c in old.columns if c != "date" and c in inc.columns]
        oc = old.set_index("date").loc[common, cols]
        nc = inc.set_index("date").loc[common, cols]
        for d in common:
            for c in cols:
                ov, nv = oc.at[d, c], nc.at[d, c]
                both_nan = pd.isna(ov) and pd.isna(nv)
                if not both_nan and ov != nv:
                    dk = str(d.date()) if d == d.normalize() else str(d)
                    revisions.setdefault(dk, {})[c] = [
                        None if pd.isna(ov) else (ov.item() if hasattr(ov, "item") else ov),
                        None if pd.isna(nv) else (nv.item() if hasattr(nv, "item") else nv),
                    ]
    if len(revisions) > max(1, len(common) // 2):
        return None, revisions
    # 接受修订前显式快照（不依赖每日屏障的"当天第一次"语义），保证每次修订可回滚
    try:
        _snapshot.freeze(cache_dir, reason=f"revision:{key}")
    except Exception as exc:
        print(f"[WARN] 修订前快照失败，拒绝接受修订 {key}: {exc}", flush=True)
        return None, None
    inc_dates = set(inc["date"])
    merged = pd.concat([old[~old["date"].isin(inc_dates)], inc], ignore_index=True)
    merged = merged.sort_values("date").reset_index(drop=True)
    return merged, revisions


def _merge_full_refresh(cached: pd.DataFrame, fresh: pd.DataFrame,
                        adjust: str, key: str, cache_dir: str,
                        allow_revisions: bool = False,
                        ) -> tuple[pd.DataFrame | None, object]:
    """全量结果接入既有缓存（T1→T2→T3），孤本历史永不截断（修复计划 Phase 1.4）。

    - fresh 为空 → 拒绝（绝不用空覆盖孤本，退市/到期合约源可能已不提供）
    - cached 独有的更早日期永远保留；fresh 独有的更早日期允许扩展（全量语境；
      增量路径仍禁回填，护栏不放松）。**raw 股票键例外**（复审 A-P1-2）：原始
      基准只增不改，内容护栏禁止回填/改值，提前扩展或 T3 接受只会产出必被
      写盘护栏撞死的合并结果（死胡同）——在合并层就拒绝并给独立缓存目录出口。
    - 重叠区三级制：T1 恒等追加 / T2 稳定比例桥接 / T3 受控修订（allow_revisions）
    - T3 规模门（复审 A-P2-4）：修订 bar 数 > 重叠区一半 = 源端方法论级历史重写
      （如换月拼接算法变更），非"个别值纠错"，拒绝自动接受，转人工对账。
    返回 ``(merged, meta)``；merged=None 时第二项为拒绝原因字符串。
    meta 含 "revisions" 时由调用方**写盘成功后**落审计日志。
    """
    if fresh is None or fresh.empty:
        return None, "全量结果为空，拒绝覆盖既有缓存"
    if cached is None or cached.empty:
        return fresh.copy(), None
    is_raw_stock = (adjust == "" and key.startswith("stock_")
                    and not key.startswith("stock_min_"))
    if is_raw_stock:
        allow_revisions = False  # raw 值修订永不可自动接受（写盘护栏必拒）
    old = cached.copy()
    new = fresh.copy()
    old["date"] = pd.to_datetime(old["date"])
    new["date"] = pd.to_datetime(new["date"])
    if (old["date"].isna().any() or new["date"].isna().any() or
            old["date"].duplicated().any() or new["date"].duplicated().any()):
        return None, "全量或缓存存在缺失或重复日期"
    if not new["date"].isin(old["date"]).any():
        return None, "全量与缓存无重叠日期"
    old_min = old["date"].min()
    earlier = new[new["date"] < old_min]
    rest = new[new["date"] >= old_min]
    if is_raw_stock and not earlier.empty:
        return None, ("raw 原始基准禁止回填更早历史（只增不改）；确需更早历史请用独立缓存目录重建"
                      "（QUANT_CACHE_DIR=<新目录> 重跑预热），勿动本缓存")
    meta = None
    if rest.empty:
        merged = old
    else:
        merged, reason = _append_daily_increment(old, rest)
        if merged is None and adjust in ("qfq", "hfq"):
            merged, meta = _bridge_adjusted_increment(old, rest, adjust)
        if merged is None and allow_revisions:
            overlap_n = len(set(old["date"]) & set(rest["date"]))
            merged, rev = _accept_source_revisions(old, rest, key, cache_dir)
            if len(rev or {}) > max(1, overlap_n // 2):
                return None, (f"源端大规模历史重写（{len(rev)}/{overlap_n} 重叠 bar 被改），"
                              "非个别值纠错，拒绝自动接受；请人工核查数据源后受控处理")
            if merged is not None:
                meta = {"revisions": rev}
        if merged is None:
            return None, reason
    missing = new[~new["date"].isin(merged["date"])]
    if not missing.empty:
        if is_raw_stock:
            return None, "raw 原始基准禁止回填历史日期"
        merged = pd.concat([missing, merged], ignore_index=True)
        merged = merged.sort_values("date").reset_index(drop=True)
    return merged, meta


def _normalize(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """统一列名为 backtrader 友好格式。"""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.rename(columns={date_col: "date"})
    # 只保留标准列，按日期升序
    cols = ["date", "open", "high", "low", "close", "volume"]
    cols = [c for c in cols if c in df.columns]
    df = df[cols].sort_values("date").reset_index(drop=True)
    # 丢弃 volume==0 噪声行（akshare 源偶发；真停牌是缺整行不是 vol=0）。
    # 只丢精确 0；NaN volume（若有）保留。真实成交必有 volume>0。
    if "volume" in df.columns:
        df = df[df["volume"] != 0].reset_index(drop=True)
    return df


def _normalize_futures(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """期货日线标准化：与 _normalize 同构，但列集扩为含 hold(持仓量)/settle(结算价)。

    期货主力/连续序列需持仓量（选主力、风控）与结算价（TSMOM 用结算价比收盘更贴近
    保证金盯市口径），故不能沿用只留 OHLCV 的 _normalize。列名规范：
    [date, open, high, low, close, volume, hold, settle]，按日期升序、丢 volume==0。
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.rename(columns={date_col: "date"})
    cols = ["date", "open", "high", "low", "close", "volume", "hold", "settle"]
    cols = [c for c in cols if c in df.columns]
    df = df[cols].sort_values("date").reset_index(drop=True)
    if "volume" in df.columns:
        df = df[df["volume"] != 0].reset_index(drop=True)
    return df


def _append_daily_increment(cached: pd.DataFrame,
                            incoming: pd.DataFrame,
                            rtol: float = 1e-12,
                            atol: float = 1e-12,
                            price_cols_only: bool = False,
                            ) -> tuple[pd.DataFrame | None, str | None]:
    """校验并追加日线增量，返回 ``(merged, reason)``。

    ``merged is None`` 表示不能安全追加，调用方必须走全量重建（qfq）或失败
    （原始键由 ``_assert_raw_append_only`` 拦截）。已有日期永远保留缓存版本，
    不使用 ``keep='last'`` 静默覆盖历史。

    容差默认 1e-12（raw 键无换算，理应逐位一致）。复权桥接复验传
    rtol=1e-4/atol=0.01：价格仅 2 位小数，重锚换算的舍入抖动 ~1e-4 量级，
    1e-12 永远过不了（P0-2）；真实污染（分红幅度 ~1e-2 相对）仍远大于此门。
    ``price_cols_only=True`` 时重叠校验只比 OHLC（volume 不随复权缩放，
    由调用方单独处理）。
    """
    if cached is None or cached.empty:
        return incoming.copy(), None
    if incoming is None or incoming.empty:
        return cached.copy(), None
    if "date" not in cached.columns or "date" not in incoming.columns:
        return None, "缺少 date 列"
    old = cached.copy()
    inc = incoming.copy()
    old["date"] = pd.to_datetime(old["date"])
    inc["date"] = pd.to_datetime(inc["date"])
    if old["date"].duplicated().any() or inc["date"].duplicated().any():
        return None, "增量或缓存存在重复日期"
    old_dates = set(old["date"])
    inc_dates = set(inc["date"])
    common = sorted(old_dates & inc_dates)
    if not common:
        return None, "增量与缓存无重叠日期"
    cols = [c for c in old.columns if c != "date" and c in inc.columns]
    if set(old.columns) - {"date"} - set(inc.columns):
        return None, "增量缺少缓存列"
    if price_cols_only:
        cols = [c for c in cols if c in ("open", "high", "low", "close")]
    if common and cols:
        old_cmp = old.set_index("date").loc[common, cols].sort_index(axis=1)
        inc_cmp = inc.set_index("date").loc[common, cols].sort_index(axis=1)
        try:
            pd.testing.assert_frame_equal(old_cmp, inc_cmp, check_dtype=False,
                                          check_exact=False, rtol=rtol, atol=atol)
        except AssertionError:
            return None, "重叠日期值发生变化"
    old_min = min(old_dates)
    old_max = max(old_dates)
    if any(d < old_min and d not in old_dates for d in inc_dates):
        return None, "增量包含缓存起点之前的新日期"
    tail = inc[inc["date"] > old_max].copy()
    if tail.empty:
        return old.sort_values("date").reset_index(drop=True), None
    merged = pd.concat([old, tail], ignore_index=True)
    merged = merged.sort_values("date").reset_index(drop=True)
    return merged, None


def _fetch_futures_daily_raw(symbol: str, start: str | None = None,
                             end: str | None = None) -> pd.DataFrame:
    """向 akshare 拉取期货日线（新浪源 futures_zh_daily_sina），返回已 _normalize_futures 的 df。

    symbol: 如 "RB0" / "AU0"（0 结尾表主力连续）。新浪源固定返回全部历史，
    无法按 start/end 增量（无该参数），故拉全量后在 _normalize_futures 后按 [start,end] 截断。
    """
    try:
        import akshare as ak
    except ImportError as e:
        raise DataFetchError("未安装 akshare，请 pip install akshare") from e

    try:
        df = ak.futures_zh_daily_sina(symbol=symbol)
        if df is None or df.empty:
            raise DataFetchError(f"akshare 返回空数据: {symbol}")
        df = _normalize_futures(df, "date")
        # 新浪源返回较长历史，默认只保留近 5 年，避免数据过长（与旧实现一致）
        if start is None:
            cutoff = datetime.now() - timedelta(days=5 * 365)
            df = df[df["date"] >= pd.Timestamp(cutoff)].reset_index(drop=True)
        else:
            if start:
                df = df[df["date"] >= pd.Timestamp(start)].reset_index(drop=True)
            if end:
                df = df[df["date"] <= pd.Timestamp(end)].reset_index(drop=True)
    except DataFetchError:
        raise
    except Exception as e:
        raise DataFetchError(f"拉取期货 {symbol} 失败: {e}") from e
    return df


def _fetch_stock_daily_raw(symbol: str, start: str, end: str, adjust: str) -> pd.DataFrame:
    """实际向 akshare 拉取一段 A 股日线（新浪源优先，东财兜底），返回已 _normalize 的 df。"""
    try:
        import akshare as ak
    except ImportError as e:
        raise DataFetchError("未安装 akshare，请 pip install akshare") from e

    # 新浪源需要带市场前缀：6开头=sh，其余(sz) = sz
    prefix = "sh" if symbol.startswith("6") else "sz"

    # 优先用新浪源（列名已是英文标准格式，且比东财源稳定）
    try:
        df = ak.stock_zh_a_daily(symbol=f"{prefix}{symbol}",
                                 start_date=start.replace("-", ""),
                                 end_date=end.replace("-", ""), adjust=adjust)
        if df is None or df.empty:
            raise DataFetchError(f"新浪源返回空: {symbol}")
        df = _normalize(df, "date")
    except DataFetchError:
        raise
    except Exception as sina_err:
        # 新浪失败则回退东财源（列名为中文，需映射）
        try:
            df = ak.stock_zh_a_hist(symbol=symbol, period="daily",
                                    start_date=start.replace("-", ""),
                                    end_date=end.replace("-", ""), adjust=adjust)
            if df is None or df.empty:
                raise DataFetchError(f"东财源返回空: {symbol}")
            col_map = {"日期": "date", "开盘": "open", "收盘": "close",
                       "最高": "high", "最低": "low", "成交量": "volume"}
            df = df.rename(columns=col_map)
            df = _normalize(df, "date")
        except DataFetchError:
            raise
        except Exception as e:
            raise DataFetchError(
                f"拉取 A 股 {symbol} 失败（新浪:{sina_err} / 东财:{e}）") from e
    return df


def get_stock_daily(symbol: str, start: str = "2020-01-01", end: str | None = None,
                    adjust: str = "qfq", read_only: bool = False,
                    skip_missing: bool = False, refresh_if_behind: bool = False) -> pd.DataFrame:
    """
    拉取 A 股日线。带本地 parquet 缓存 + 增量更新。

    缓存策略：
    - 有效期内（max_cache_days）：直接读缓存，不碰网络（最快路径）
    - 过期但距上次全量未超过 full_refresh_days：增量补新数据，带重叠日校验——
      两段 close 在重叠日不一致（除权→qfq 重定锚）则该股全量重拉；空窗
      （周末/节假日/停牌）记录检查时间并返回缓存，不重拉（审计#2/#13）
    - 超过 full_refresh_days / 无缓存 / 检出复权基准漂移：全量重拉（刷新 qfq 基准）

    read_only: 只读缓存，不联网、不写入、不迁移。缺键时抛出 StrictCacheMiss。
        非严格只读诊断可用 skip_missing 尝试其他起始日期的缓存，无缓存返回空表。

    symbol: 6位股票代码，如 "000001"
    start/end: 日期字符串 YYYY-MM-DD
    adjust: 复权类型 qfq/hfq/""(不复权)
    返回: DataFrame[date, open, high, low, close, volume]
    """
    cfg = _load_config()
    cache_dir = cfg.get("cache_dir", "data/cache")
    max_days = cfg.get("max_cache_days", 1)
    full_refresh_days = cfg.get("full_refresh_days", 30)

    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")

    # 缓存键不含 end（增量模式下 end 始终是今天），避免跨次 miss 重复拉
    key = f"stock_{symbol}_{adjust}_{start}"
    path = _cache_path(cache_dir, key)

    # 严格 cache-only（P1-4 钉住快照运行）：命中即读（跳过 TTL——冻结数据的"过期"是常态，
    # 钉住语义=接受冻结状态），未命中 fail-loud。绝不拉网、绝不写、绝不增量。
    if cfg.get("strict_cache"):
        if not path.exists():
            raise _snapshot.StrictCacheMiss(
                f"严格缓存模式：快照缺 {path.name}（拒绝拉网/落盘；"
                f"检查快照完整性，或去掉 --snapshot / QUANT_STRICT_CACHE 改常规模式）")
        return pd.read_parquet(path)

    # read_only：严格 cache-only。命中则读，跳过一切过期/增量/写逻辑；未命中直接失败，
    # 不允许 worker 在只读回测期间联网或写入活动缓存。
    if read_only:
        if path.exists():
            return pd.read_parquet(path)
        # 可缺文件，但解析失败应中止，避免把损坏的缓存误判为无行情。
        if skip_missing:
            candidates = path.parent.glob(f"stock_{symbol}_{adjust}_*.parquet")
            best = None
            for candidate in sorted(candidates):
                df = pd.read_parquet(candidate)
                if df.empty:
                    continue
                lo = pd.Timestamp(df["date"].min())
                if best is None or (lo < best[0]):
                    best = (lo, df)
            if best is not None:
                df = best[1]
                return df[(df["date"] >= pd.Timestamp(start)) &
                          (df["date"] <= pd.Timestamp(end or "2199-12-31"))]
            return pd.DataFrame()
        raise _snapshot.StrictCacheMiss(
            f"只读模式缓存缺失: {path.name}（拒绝联网/写盘；修复：运行 python scripts/prewarm_cache.py "
            f"--daily --start {start} --adjust '{adjust}' 预热后重跑；键含 start，起点不同即不同文件）")

    # 1) 快路径：缓存未过期，直接读
    if not _need_refresh(path, max_days):
        cached = pd.read_parquet(path)
        if not refresh_if_behind or (not cached.empty and pd.Timestamp(cached.date.iloc[-1]) >= pd.Timestamp(end)):
            return cached

    # 2) 增量路径：有缓存且距上次全量未超期 → 只补新数据（带重叠校验，审计#2/#13）。
    #    锚定新鲜门（2026-10-23 接缝加固）：距上次全量重锚超 reanchor_days 也放弃
    #    增量走全量——除权后源端历史再生成期内，增量段内部锚切换是重叠校验的盲区，
    #    周期性全量重锚把漏网接缝的存活期压到 ≤ 一个重锚周期（见 _anchor_fresh）。
    if (path.exists() and not _need_full_refresh(path, full_refresh_days)
            and _anchor_fresh(cache_dir, key, cfg)):
        try:
            cached = pd.read_parquet(path)
            if not cached.empty:
                last_date = pd.Timestamp(cached["date"].iloc[-1]).strftime("%Y-%m-%d")
                # 已是最新（今天/最近交易日），无需拉取
                if last_date >= end:
                    return cached
                # 只拉新数据，但起点往前多压 10 个日历日（≥5 个交易日重叠）做校验：
                # qfq 前复权随除权事件整体重定基准——akshare 对全列除以当日 qfq 因子后才
                # 按日期切片，两次拉取间若有除权，增量段（"今天锚定"）与缓存段（"上次
                # 锚定"）在重叠日的价格不一致；直接拼接会在接缝处留下 ≈ 股息率的永久
                # 收益缺口（审计#2）。重叠日 close 对不上 → 该股整体全量重拉重定基准。
                inc_start = (pd.Timestamp(last_date) - timedelta(days=10)).strftime("%Y-%m-%d")
                try:
                    inc = _fetch_stock_daily_raw(symbol, inc_start, end, adjust)
                except DataFetchError as e:
                    # 空增量窗（周末/节假日/停牌/退市）：双源明确"返回空" → 非错误，
                    # 标记后返回缓存（审计#13：原异常被外层捕获
                    # → 意外落到全量路径重拉全史，数小时+封IP风险）。网络类错误
                    # （非"返回空"）继续外抛 → 走外层原全量重试路径，不被误当空窗。
                    if "返回空" not in str(e):
                        raise
                    inc = None
                rebase = False
                bridge_meta = None
                if inc is not None and not inc.empty:
                    merged, merge_reason = _append_daily_increment(cached, inc)
                    if merged is None:
                        # 老历史可能已无法从源端重拉；若是稳定的 qfq/hfq 整体锚变化，
                        # 先把新片段桥接到旧坐标，再追加。比例不稳定时才进入全量路径。
                        merged, bridge_meta = _bridge_adjusted_increment(
                            cached, inc, adjust)
                        if merged is None:
                            # 重叠历史有任何非稳定变化、无重叠或出现回填时，不覆盖旧行；
                            # qfq 走下方覆盖检查，原始键由 append-only 护栏拒绝污染。
                            rebase = True
                if not rebase:
                    if inc is not None and not inc.empty:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        _atomic_write_parquet(path, merged)  # 审计#14：非原子写 → 原子写
                        if bridge_meta is not None:
                            _record_bridge(cache_dir, key, bridge_meta)
                        return merged
                    # 增量拉取为空（如周末/节假日/停牌），单独标记本次检查过
                    _mark_checked(path)
                    return cached
                # rebase=True → 落到下方全量路径整体重定基准
        except Exception:
            # 增量失败则回退全量，保证不因增量逻辑中断
            pass

    # 3) 全量路径：无缓存 / 已超 full_refresh_days / 增量失败兜底 / 检出复权基准漂移 /
    #    重锚超期（2026-10-23 接缝加固）。全量=单源单锚整段一致，天然无接缝。
    df = _fetch_stock_daily_raw(symbol, start, end, adjust)
    bridge_meta = None
    rev_meta = None
    if path.exists():
        cached = pd.read_parquet(path)
        # T1→T2→T3 三级接入；cached 独有的更早历史（孤本）永不截断。
        # 空全量绝不用来覆盖非空缓存（_merge_full_refresh 内拒绝）。
        merged, meta = _merge_full_refresh(
            cached, df, adjust, key, cache_dir,
            allow_revisions=_revisions_allowed(cfg) and bool(adjust))
        if merged is None:
            if adjust == "":
                # raw 原始基准只增不改：--apply-revisions/--rebase 的写盘必被
                # 内容护栏撞死（复审 A-P1-2），不得指引必崩命令。
                raise DataFetchError(
                    f"raw 全量结果与原始基准冲突 {path.name}（{meta}）：原始键只增不改，"
                    f"本框架拒绝自动接受源端对 raw 历史的改动。运行 python scripts/cache_reconcile.py "
                    f"--key {key} 查看差异；确认为源错误则保留缓存等待源修复，确需采用新值请用"
                    f"独立缓存目录重建（QUANT_CACHE_DIR=<新目录> 重跑预热），绝不删本缓存")
            raise DataFetchError(
                f"{adjust} 全量结果与缓存存在非稳定修订 {path.name}（{meta}）："
                f"运行 python scripts/cache_reconcile.py --key {key} 查看差异并受控处理"
                "（诊断判 T2 用 --rebase 显式重锚 / 判 T3 用 --apply-revisions 接受源修订；绝不删缓存）")
        df = merged
        if isinstance(meta, dict) and "bridge_old_over_new" in meta:
            bridge_meta = meta
        if isinstance(meta, dict) and meta.get("revisions"):
            rev_meta = meta["revisions"]
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_parquet(path, df)  # 审计#14：全仓日线路径统一原子写，防半截 parquet
    _record_anchor(cache_dir, key)   # 全量重锚完成时刻（供 _anchor_fresh 周期性强制）
    if bridge_meta is not None:
        _record_bridge(cache_dir, key, bridge_meta)
    if rev_meta:
        # 写盘成功后才落修订日志（日志不得声称未落盘的接受）
        _record_revisions(cache_dir, key, rev_meta)
        print(f"[WARN] {key} 全量接入接受了 {len(rev_meta)} 天源修订（快照可回滚，"
              f"日志 .revisions.json）", flush=True)
    return df


def get_futures_daily(symbol: str, start: str | None = None, end: str | None = None,
                      read_only: bool = False) -> pd.DataFrame:
    """
    拉取期货主力连续日线（新浪源，代码以 0 结尾表主力）。

    symbol: 如 "RB0"(螺纹钢主力) / "AU0"(黄金主力)

    与 get_stock_daily 同范式的本地缓存 + 增量更新：
    - 有效期内直读缓存（最快路径）
    - 过期但距上次全量未超 full_refresh_days：只增量补 last_date+1→end 的新数据
    - 超过 full_refresh_days 或无缓存：全量重拉
    read_only: True = cache-only（命中即读、不拉网不写）；未命中才回退拉取。

    返回: DataFrame[date, open, high, low, close, volume, hold, settle]
          （列集比旧版多 hold/settle；消费方若只需 OHLCV，取这几列即可，向后兼容）
    """
    cfg = _load_config()
    cache_dir = cfg.get("cache_dir", "data/cache")
    max_days = cfg.get("max_cache_days", 1)
    full_refresh_days = cfg.get("full_refresh_days", 30)

    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")

    # 缓存键不含 end（增量模式下 end 始终是今天），schema 增列无需迁移，键仍 futures_{symbol}
    key = f"futures_{symbol}"
    path = _cache_path(cache_dir, key)

    # 严格 cache-only（P1-4）：命中即读、未命中 fail-loud（原 read_only 未命中回退拉取
    # 的语义只属 worker 预热兜底，严格模式不承担该语义——快照必须不可写）。
    if cfg.get("strict_cache"):
        if not path.exists():
            raise _snapshot.StrictCacheMiss(f"严格缓存模式：快照缺 {path.name}")
        return pd.read_parquet(path)

    # read_only：严格 cache-only；命中即读，未命中不联网、不写盘。
    if read_only:
        if path.exists():
            return pd.read_parquet(path)
        raise _snapshot.StrictCacheMiss(
            f"只读模式缓存缺失: {path.name}（拒绝联网/写盘；修复：运行 python scripts/prewarm_cache.py --futures 预热后重跑）")

    # 1) 快路径：缓存未过期直读
    if not _need_refresh(path, max_days):
        return pd.read_parquet(path)

    # 2) 增量路径：有缓存且未超 full_refresh_days → 只补 last_date→end
    #    （新浪源无区间参数，inc 从 last_date 起 → 重叠至多最后 1 bar）
    if path.exists() and not _need_full_refresh(path, full_refresh_days):
        try:
            cached = pd.read_parquet(path)
            if not cached.empty:
                last_date = pd.Timestamp(cached["date"].iloc[-1]).strftime("%Y-%m-%d")
                if last_date >= end:
                    return cached
                # 新浪源无 start/end 增量参数，只能拉全量再截断（受 full_refresh_days 约束）
                inc = _fetch_futures_daily_raw(symbol, last_date, end)
                if inc is not None and not inc.empty:
                    # 原 concat+keep="last" 会静默覆盖重叠历史；改三级校验（P0-4 同款）
                    merged, reason = _append_daily_increment(cached, inc)
                    _rev = None
                    if merged is None:
                        # 仅最后 1 bar 变化 = 结算价 provisional→final 等常规源纠错（T3）
                        common = set(pd.to_datetime(cached["date"])) & set(pd.to_datetime(inc["date"]))
                        last_ts = pd.Timestamp(cached["date"].iloc[-1])
                        if common == {last_ts} and _revisions_allowed(cfg, futures=True):
                            merged, _rev = _accept_source_revisions(
                                cached, inc, key, cache_dir)
                    if merged is None:
                        print(f"[WARN] 期货主连增量校验失败，降级返回缓存: {path.name} ({reason})；"
                              f"受控处理: python scripts/cache_reconcile.py --key {key}",
                              flush=True)
                        _mark_checked(path)
                        return cached
                    _atomic_write_parquet(path, merged)
                    if _rev:
                        _record_revisions(cache_dir, key, _rev)
                    return merged
                _mark_checked(path)  # 无新数据，单独标记已检查
                return cached
        except Exception as e:
            # 网络/源故障（含返回空）：降级返回缓存，不中断回测
            print(f"[WARN] 期货主连增量拉取失败，降级返回缓存: {path.name}: {str(e)[:80]}",
                  flush=True)
            _mark_checked(path)
            return cached

    # 3) 全量路径：无缓存 / 超 full_refresh_days。合并而非覆盖（孤本保护）。
    try:
        df = _fetch_futures_daily_raw(symbol, start, end)
    except Exception as e:
        if path.exists():
            print(f"[WARN] 期货主连全量拉取失败，降级返回缓存: {path.name}: {str(e)[:80]}", flush=True)
            return pd.read_parquet(path)
        raise
    meta = None
    if path.exists():
        cached = pd.read_parquet(path)
        merged, meta = _merge_full_refresh(
            cached, df, "", key, cache_dir,
            allow_revisions=_revisions_allowed(cfg, futures=True))
        if merged is None:
            print(f"[WARN] 期货主连全量无法安全接入缓存，降级返回缓存: {path.name} ({meta})；"
                  f"受控处理: python scripts/cache_reconcile.py --key {key}", flush=True)
            return cached
        df = merged
    _atomic_write_parquet(path, df)
    if isinstance(meta, dict) and meta.get("revisions"):
        _record_revisions(cache_dir, key, meta["revisions"])
        print(f"[WARN] {key} 期货主连全量接入接受了 {len(meta['revisions'])} 天源修订"
              f"（快照可回滚，日志 .revisions.json）", flush=True)
    return df


def load_symbol(symbol: str, market: str = "stock", **kwargs) -> pd.DataFrame:
    """
    统一入口：按市场分发。
    market: "stock" / "futures"
    """
    if market == "stock":
        return get_stock_daily(symbol, **kwargs)
    elif market == "futures":
        return get_futures_daily(symbol, **kwargs)
    raise ValueError(f"未知市场: {market}")


# ============ 多因子选股：指数成分股 + 批量下载 ============

# 常用指数代码
INDEX_SYMBOLS = {
    "csi300": "000300",   # 沪深300（基准）
    "csi500": "000905",   # 中证500
    "csi1000": "000852",  # 中证1000
}
# csi_all = csi300∪csi500∪csi1000 逻辑并集（1800 只，三者零重叠 = 全市场频谱），
# 无单一 akshare 指数代码，在 get_index_constituents 内特判聚合，不进 INDEX_SYMBOLS。
# get_index_real_daily 不支持 csi_all（无真实指数行情），调用方须传真实指数名。
COMPOSITE_UNIVERSES = {"csi_all": ["csi300", "csi500", "csi1000"]}


def list_cached_symbols(start: str = "2016-11-24", adjust: str = "qfq",
                        cache_dir: str | None = None) -> list[str]:
    """枚举**已有日线缓存**的全部标的（只读磁盘目录，不拉网、不写盘）。

    按本地日线缓存枚举动态池候选，避免用今天的指数成分代替历史快照。

    start/adjust 决定读哪个缓存键（必须与训练实际使用的键一致，见 serving_train_start）。
    返回按代码排序（§10 确定性），无缓存返回空列表。
    """
    cfg = _load_config()
    root = Path(__file__).resolve().parents[3]
    cache_root = root / (cache_dir or cfg.get("cache_dir", "data/cache"))
    if not cache_root.exists():
        return []
    prefix = f"stock_"
    suffix = f"_{adjust}_{start}.parquet"
    out = []
    for p in cache_root.glob(f"{prefix}*{suffix}"):
        name = p.name
        if not name.endswith(suffix):
            continue
        sym = name[len(prefix):-len(suffix)]
        if len(sym) == 6 and sym.isdigit():
            out.append(sym)
    return sorted(set(out))


def get_index_constituents(index_name: str, read_only: bool = False) -> list[str]:
    """
    获取指数成分股代码列表。

    index_name: "csi300" / "csi500" / "csi1000" / "csi_all"（= 三者并集 1800 只）
    返回: 6位股票代码列表

    read_only: True = cache-only（命中即读、不拉网不写）；未命中直接失败。
    """
    cfg = _load_config()
    cache_dir = cfg.get("cache_dir", "data/cache")
    max_days = cfg.get("max_cache_days", 1)

    # 复合并集 universe（csi_all）：聚合成分股并去重，缓存键 const_csi_all。
    # 无 akshare 单接口，递归拉三指数再并集。
    if index_name in COMPOSITE_UNIVERSES:
        path = _cache_path(cache_dir, f"const_{index_name}")
        # 严格 cache-only（P1-4）：命中即读、未命中 fail-loud，不递归拉子指数
        if cfg.get("strict_cache"):
            if not path.exists():
                raise _snapshot.StrictCacheMiss(f"严格缓存模式：快照缺 {path.name}")
            return pd.read_parquet(path)["symbol"].tolist()
        if read_only:
            if path.exists():
                return pd.read_parquet(path)["symbol"].tolist()
            raise _snapshot.StrictCacheMiss(
                f"只读模式缓存缺失: {path.name}（拒绝联网/写盘；修复：运行 python scripts/prewarm_cache.py --constituents 预热后重跑）")
        elif not _need_refresh(path, max_days):
            return pd.read_parquet(path)["symbol"].tolist()
        seen: list[str] = []
        seen_set: set[str] = set()
        for sub in COMPOSITE_UNIVERSES[index_name]:
            for s in get_index_constituents(sub, read_only=read_only):
                if s not in seen_set:
                    seen_set.add(s)
                    seen.append(s)
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_parquet(path, pd.DataFrame({"symbol": seen}))
        return seen

    code = INDEX_SYMBOLS.get(index_name)
    if code is None:
        raise ValueError(f"未知指数: {index_name}，可选: {list(INDEX_SYMBOLS)}")

    path = _cache_path(cache_dir, f"const_{index_name}")

    # 严格 cache-only（P1-4）：命中即读、未命中 fail-loud，绝不走拉取/陈旧缓存兜底
    if cfg.get("strict_cache"):
        if not path.exists():
            raise _snapshot.StrictCacheMiss(f"严格缓存模式：快照缺 {path.name}")
        return pd.read_parquet(path)["symbol"].tolist()

    if read_only:
        if path.exists():
            return pd.read_parquet(path)["symbol"].tolist()
        raise _snapshot.StrictCacheMiss(
            f"只读模式缓存缺失: {path.name}（拒绝联网/写盘；修复：运行 python scripts/prewarm_cache.py --constituents 预热后重跑）")
    elif not _need_refresh(path, max_days):
        return pd.read_parquet(path)["symbol"].tolist()

    try:
        import akshare as ak
        df = ak.index_stock_cons_csindex(symbol=code)
        if df is None or df.empty:
            raise DataFetchError(f"成分股返回空: {index_name}")
        symbols = df["成分券代码"].astype(str).str.zfill(6).tolist()
    except Exception as e:
        # 拉取失败（含超时/空返回）→ 陈旧缓存兜底：成分股日变更极小，
        # 宁可用旧一天的名单也不能让回测挂死/中断（2026-10-15 事故的根治）。
        # 无任何本地缓存才向上抛（预热过的环境不该走到这）。
        if path.exists():
            print(f"[WARN] {index_name} 成分股拉取失败（{type(e).__name__}: {e}），"
                  f"退回陈旧本地缓存", flush=True)
            return pd.read_parquet(path)["symbol"].tolist()
        raise DataFetchError(f"获取 {index_name} 成分股失败且无本地缓存: {e}") from e

    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_parquet(path, pd.DataFrame({"symbol": symbols}))
    return symbols


def describe_index_constituents(index_name: str, symbols: list[str] | None = None) -> dict:
    """Describe the temporal provenance of an index constituent cache.

    The current AkShare endpoint and cache schema contain a plain ``symbol``
    column only; they do not contain effective dates.  Returning this fact as
    metadata makes the survivor-bias boundary visible in reports without
    pretending that today's list is point-in-time historical membership.
    This helper is read-only and never fetches or writes data.
    """
    cfg = _load_config()
    cache_dir = Path(cfg.get("cache_dir", "data/cache"))
    if index_name in COMPOSITE_UNIVERSES:
        parts = [describe_index_constituents(sub) for sub in COMPOSITE_UNIVERSES[index_name]]
        n = len(set(symbols or [])) if symbols is not None else sum(p["n_symbols"] for p in parts)
        return {
            "index": index_name,
            "source": "latest_constituent_snapshot_union",
            "point_in_time": False,
            "point_in_time_supported": False,
            "effective_date_column": None,
            "n_symbols": n,
            "components": parts,
        }
    path = _cache_path(str(cache_dir), f"const_{index_name}")
    n = len(symbols) if symbols is not None else None
    has_date = False
    date_col = None
    if path.exists():
        try:
            cols = pd.read_parquet(path, columns=None).columns
            date_col = "date" if "date" in cols else ("effective_date" if "effective_date" in cols else None)
            has_date = date_col is not None
            if n is None:
                n = len(pd.read_parquet(path, columns=["symbol"]))
        except Exception:
            pass
    return {
        "index": index_name,
        "source": "point_in_time" if has_date else "latest_constituent_snapshot",
        "point_in_time": bool(has_date),
        # A dated column alone is only provenance metadata.  The current
        # loader still reads the complete symbol column and does not filter by
        # each backtest date, so it cannot yet claim point-in-time selection.
        "point_in_time_supported": False,
        "effective_date_column": date_col,
        "n_symbols": int(n or 0),
        "cache_path": str(path),
    }


def validate_constituent_provenance(metadata: dict,
                                    require_point_in_time: bool = False) -> None:
    """Fail loudly when a run requires dated membership but only latest lists exist.

    The default keeps historical behavior unchanged.  Callers that are preparing a
    point-in-time backtest can opt in and avoid silently treating today's members as
    historical constituents.

    当前静态成分加载路径读全量 symbol 列，不按回测日过滤。只有回测显式启用
    ``universe_provenance.point_in_time`` 并使用 dated constituent timeline 后，
    ``point_in_time_supported`` 才能为真。仅给静态缓存增加日期列不能通过本门禁。
    """
    if not require_point_in_time:
        return
    missing = [
        key for key in ("selection", "benchmark")
        if not bool((metadata.get(key) or {}).get("point_in_time"))
        or not bool((metadata.get(key) or {}).get("point_in_time_supported"))
    ]
    if missing:
        raise ValueError(
            "要求 point-in-time 成分，但当前选股路径不支持 PIT: "
            + ", ".join(missing)
            + "。静态成分加载器读取全量 symbol 列、不按回测日期过滤，缓存即便带生效日期字段"
            "也不构成 PIT 选股。仅积累快照或导入带生效日期的成分表不会自动改变静态加载路径。"
            "可执行出口："
            "① 设 multifactor.universe_provenance.require_point_in_time=false（默认值），"
            "按最新成分运行，幸存者偏差边界已在报告 universe_metadata 中如实标注；"
            "② 确需 PIT 选股：待 load_snapshot_as_of 接入选股闭环（合入后跟进项）后再开启。"
        )


def _migrate_legacy_cache(cache_dir: str, symbol: str, adjust: str, start: str) -> None:
    """旧缓存键带 end 日期（stock_{sym}_{adj}_{start}_{end}），新键不带 end。
    若新键缺失但存在旧键文件，把最近一个旧文件重命名过来，避免重复全量拉取。"""
    root = Path(__file__).resolve().parents[3]
    cache_root = root / cache_dir
    if not cache_root.exists():
        return
    new_key = f"stock_{symbol}_{adjust}_{start}"
    new_path = cache_root / f"{new_key}.parquet"
    if new_path.exists():
        return
    # 找该标的所有旧缓存（不同 end），取 mtime 最新的
    prefix = f"stock_{symbol}_{adjust}_{start}_"
    legacy = sorted(cache_root.glob(f"{prefix}*.parquet"),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    if legacy:
        try:
            legacy[0].rename(new_path)
        except Exception:
            pass


def _classify_fetch_error(e: Exception) -> str:
    """批量失败三分类（Phase 6）：预热缺失 / 合并守卫 / 网络与源。

    合并守卫类失败指示系统性数据问题（复权漂移/源修订），≥1 即须额外告警；
    网络类多为个别抖动，预热缺失走预热命令出口。
    """
    if isinstance(e, _snapshot.StrictCacheMiss):
        return "cache_missing"
    msg = str(e)
    if "cache_reconcile" in msg or "拒绝覆盖" in msg or "非稳定修订" in msg:
        return "merge_guard"
    return "fetch_error"


def _write_failure_manifest(
    kind: str, failures: Iterable[tuple[str, str, str]]
) -> str | None:
    """全部写完后发布清单，写入失败时返回 None。"""
    folder = Path("reports")
    try:
        folder.mkdir(exist_ok=True)
        prefix = f"fetch_failures_{kind}_{datetime.now():%Y%m%d_%H%M%S}_"
        with tempfile.TemporaryDirectory(dir=folder, prefix=prefix) as tmp:
            target = folder / f"{Path(tmp).name}.txt"
            pending = Path(tmp) / "pending"
            with pending.open("w", encoding="utf-8") as report:
                for symbol, reason, category in failures:
                    report.write(f"{symbol}\t{category}\t{reason}\n")
            pending.replace(target)
        return str(target)
    except OSError:
        return None


def _check_batch_coverage(kind: str, out: dict, failures: list[tuple[str, str, str]],
                          cfg: dict, prewarm_cmd: str,
                          exempt: bool = False, progress: bool = True,
                          manifest: str | None = None) -> None:
    """批量覆盖率红线（Phase 6）：成功数/请求数 < data.min_batch_coverage → raise。

    静默缩池是比崩溃更糟的失败——池子悄悄变小，结果看似正常实则不可采信。
    降级可以，降级到红线以下必须升级为 C 类报错（报错含预热命令，照做重跑即过）。
    exempt=True（skip_missing 诊断模式）或 min_batch_coverage<=0 时不拦截。
    """
    n = len(out)
    if n == 0:
        return
    guard_fails = [s for s, _e, cls in failures if cls == "merge_guard"]
    if guard_fails:
        examples = ",".join(guard_fails[:10])
        message = (
            f"{kind}批量出现 {len(guard_fails)} 只合并守卫失败，"
            f"涉及 {examples}。请逐只运行 "
            "python scripts/cache_reconcile.py --key <缓存键> 诊断"
        )
        if progress:
            print(f"[WARN] {message}", flush=True)
        else:
            _LOGGER.warning("%s", message)
    ok_n = sum(1 for df in out.values() if df is not None and not df.empty)
    cov = ok_n / n
    threshold = float(cfg.get("min_batch_coverage", 0.95))
    if exempt or threshold <= 0 or cov >= threshold:
        return
    detail = f"失败明细见 {manifest}" if manifest else "失败清单写入失败"
    if not failures:
        detail = "请核对行情有效日期和请求范围"
    raise DataFetchError(
        f"{kind}数据覆盖不足: {ok_n}/{n}={cov:.1%} < 红线 {threshold:.0%}"
        f"（data.min_batch_coverage），结果不可采信。修复：运行 {prewarm_cmd} "
        f"预热后重跑；{detail}"
    )


def _collect_stock_batch(
    symbols: list[str],
    load: Callable[[str], pd.DataFrame],
    *,
    kind: str,
    workers: int,
    cfg: dict,
    progress: bool,
    prewarm_cmd: str,
    exempt: bool = False,
) -> dict[str, pd.DataFrame]:
    """收集股票行情，按请求顺序返回，只有取数失败和空表参与降级。

    缺失必需缓存、解析错误和其他未预期异常直接传给调用方。
    """
    label = {"daily": "日线", "minute": "分钟"}[kind]
    rows: dict[str, pd.DataFrame] = {}
    failures: list[tuple[str, str, str]] = []
    manifest = None
    complete = False
    with futures.ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(load, symbol): symbol for symbol in symbols}
        try:
            for done, task in enumerate(futures.as_completed(tasks), 1):
                symbol = tasks[task]
                try:
                    frame = task.result()
                except _snapshot.StrictCacheMiss as error:
                    failures.append(
                        (symbol, type(error).__name__, "cache_missing")
                    )
                    raise
                except DataFetchError as error:
                    # 供应商异常正文可能包含请求参数，只保留类型和分类。
                    category = _classify_fetch_error(error)
                    failures.append((symbol, type(error).__name__, category))
                    frame = pd.DataFrame()
                else:
                    if frame.empty:
                        failures.append((symbol, "无行情记录", "empty_result"))
                rows[symbol] = frame
                if progress and (done % 100 == 0 or done == len(symbols)):
                    print(f"  [{done}/{len(symbols)}] 已处理...")
            complete = True
        finally:
            if not complete:
                for task in tasks:
                    task.cancel()
            if failures:
                manifest = _write_failure_manifest(kind, sorted(failures))
                _LOGGER.warning(
                    "%s批量取数发现 %d/%d 只缺失，%s。%s",
                    label, len(failures), len(symbols),
                    "按空表计入覆盖率" if complete else "本批中止",
                    manifest or "失败清单写入失败",
                )

    _check_batch_coverage(
        label, rows, failures, cfg, prewarm_cmd,
        exempt=exempt, progress=progress, manifest=manifest,
    )
    return {symbol: rows[symbol] for symbol in symbols}


def get_batch_daily(symbols: list[str], start: str = "2020-01-01",
                    adjust: str = "qfq", progress: bool = True,
                    read_only: bool = False, skip_missing: bool = False) -> dict[str, pd.DataFrame]:
    """
    批量拉取多只股票日线，返回 {symbol: DataFrame}。

    并发拉取（线程池，受 fetch_workers 限制，防 akshare/新浪源限流）。
    取数失败时保留空表并检查覆盖率。严格快照缺键或解析错误直接抛出。
    read_only 禁止更新缓存。非严格只读诊断可用 skip_missing 允许缺键。
    """
    cfg = _load_config()
    cache_dir = cfg.get("cache_dir", "data/cache")

    def load(symbol: str) -> pd.DataFrame:
        if not read_only and not cfg.get("strict_cache"):
            _migrate_legacy_cache(cache_dir, symbol, adjust, start)
        return get_stock_daily(
            symbol, start=start, adjust=adjust,
            read_only=read_only, skip_missing=skip_missing,
        )

    return _collect_stock_batch(
        symbols, load, kind="daily", cfg=cfg, progress=progress,
        workers=max(1, int(cfg.get("fetch_workers", 8))),
        prewarm_cmd=(
            f"python scripts/prewarm_cache.py --daily --start {start} "
            f"--adjust '{adjust}'"
        ),
        exempt=read_only and skip_missing and not cfg.get("strict_cache"),
    )


def get_index_daily(symbols: list[str], price_dfs: dict[str, pd.DataFrame],
                    start: str = "2020-01-01",
                    membership_by_date: dict | None = None) -> pd.DataFrame:
    """
    由成分股价格合成指数日净值（等权，起点归1），用作回测基准的近似。
    比 akshare 的指数行情接口更稳，且与成分股数据口径一致。
    """
    import numpy as np
    # 取所有股票的日收益率，对齐日期
    rets = {}
    for sym, df in price_dfs.items():
        if df.empty:
            continue
        r = df.set_index("date")["close"].pct_change()
        rets[sym] = r
    if not rets:
        return pd.DataFrame()
    ret_df = pd.DataFrame(rets)
    # 等权：每日截面均值收益。PIT 模式按当日可见成分筛选，缺失行情仍由
    # pandas mean(skipna=True) 处理；默认 None 保持原固定成分口径。
    if membership_by_date is None:
        daily_ret = ret_df.mean(axis=1)
    else:
        values = []
        for dt, row in ret_df.iterrows():
            members = membership_by_date.get(pd.Timestamp(dt).normalize(), ())
            columns = sorted(s for s in members if s in ret_df.columns)
            values.append(row[columns].mean() if columns else np.nan)
        daily_ret = pd.Series(values, index=ret_df.index, dtype="float64")
    daily_ret = daily_ret[daily_ret.index >= pd.Timestamp(start)]
    # 第一行 pct_change 为 nan，填 0 作为起点，并丢弃仍为 nan 的行
    daily_ret = daily_ret.fillna(0.0)
    nav = (1 + daily_ret).cumprod()
    return pd.DataFrame({"date": nav.index, "nav": nav.values})


def _fetch_index_real_raw(code: str, start: str, end: str) -> pd.DataFrame:
    """向 akshare 拉取真实指数日线 OHLCV，返回已 _normalize 的 df。

    新浪源优先（stock_zh_index_daily，列名已英文、更稳，同 _fetch_stock_daily_raw 范式），
    东财 index_zh_a_hist 兜底（本环境东财源常连不上）。

    指数行情无复权概念（非个股），故无 adjust 参数。RSRS 等择时需真实 high/low 做回归，
    故必须用真实指数行情而非 get_index_daily 的成分股合成版（合成版只有 nav 无 high/low）。

    新浪源 stock_zh_index_daily 无 start/end 参数（固定返回全部历史），需在 _normalize 后
    按 [start,end] 截断；东财源带 start/end。code 需带市场前缀（6/0 开头指数=sh，3/9 开头=sz）。
    """
    try:
        import akshare as ak
    except ImportError as e:
        raise DataFetchError("未安装 akshare，请 pip install akshare") from e

    # 指数代码前缀：000300/000905/000852 是沪市指数(sh)，3xxxxx 是深市(sz)
    prefix = "sh" if code.startswith(("0", "6")) else "sz"

    # 优先新浪源（列名已英文标准格式，且比东财源稳定）
    try:
        df = ak.stock_zh_index_daily(symbol=f"{prefix}{code}")
        if df is None or df.empty:
            raise DataFetchError(f"新浪源指数返回空: {code}")
        df = _normalize(df, "date")
        # 新浪源无 start/end 参数，截断到请求区间
        if start or end:
            mask = pd.Series(True, index=df.index)
            if start:
                mask &= df["date"] >= pd.Timestamp(start)
            if end:
                mask &= df["date"] <= pd.Timestamp(end)
            df = df[mask].reset_index(drop=True)
    except DataFetchError:
        raise
    except Exception as sina_err:
        # 回退东财源（列名中文，需映射；带 start/end）
        try:
            df = ak.index_zh_a_hist(symbol=code, period="daily",
                                    start_date=start.replace("-", ""),
                                    end_date=end.replace("-", ""))
            if df is None or df.empty:
                raise DataFetchError(f"东财源指数返回空: {code}")
            col_map = {"日期": "date", "开盘": "open", "收盘": "close",
                       "最高": "high", "最低": "low", "成交量": "volume"}
            df = df.rename(columns=col_map)
            df = _normalize(df, "date")
        except DataFetchError:
            raise
        except Exception as e:
            raise DataFetchError(
                f"拉取指数行情 {code} 失败（新浪:{sina_err} / 东财:{e}）") from e
    return df


def get_index_real_daily(index_name: str, start: str = "2015-01-01", end: str | None = None,
                         read_only: bool = False) -> pd.DataFrame:
    """拉取真实指数日线 OHLCV（含 high/low），带本地 parquet 缓存 + 增量更新。

    与 get_stock_daily 同范式（缓存键/原子写/增量/read_only），但：
    - 指数无复权（无 adjust 维度），缓存键仅含 index_name
    - 默认 start 较早（2015）：RSRS z-score 标准化窗口 M=600≈2.4年交易日，需足够历史预热

    index_name: "csi300"/"csi500"/"csi1000"
    返回: DataFrame[date, open, high, low, close, volume]，升序。

    read_only: True = cache-only（命中即读、不拉网不写）；未命中直接失败。
    """
    from datetime import datetime as _dt

    cfg = _load_config()
    cache_dir = cfg.get("cache_dir", "data/cache")
    max_days = cfg.get("max_cache_days", 1)
    full_refresh_days = cfg.get("full_refresh_days", 30)

    code = INDEX_SYMBOLS.get(index_name)
    if code is None:
        raise ValueError(f"未知指数: {index_name}，可选: {list(INDEX_SYMBOLS)}")

    path = _cache_path(cache_dir, f"index_real_{index_name}")
    end = end or _dt.now().strftime("%Y-%m-%d")

    # 严格 cache-only（P1-4）：命中即读、未命中 fail-loud
    if cfg.get("strict_cache"):
        if not path.exists():
            raise _snapshot.StrictCacheMiss(f"严格缓存模式：快照缺 {path.name}")
        return pd.read_parquet(path)

    # read_only：cache-only
    if read_only:
        if path.exists():
            return pd.read_parquet(path)
        raise _snapshot.StrictCacheMiss(
            f"只读模式缓存缺失: {path.name}（拒绝联网/写盘；修复：运行 python scripts/prewarm_cache.py --index 预热后重跑）")

    # 1) 快路径：缓存未过期直读
    if not _need_refresh(path, max_days):
        return pd.read_parquet(path)

    # 2) 增量路径：有缓存且未超 full_refresh_days → 只补 last_date+1→end
    if path.exists():
        try:
            cached = pd.read_parquet(path)
        except Exception as e:
            # 缓存文件自身损坏（复审 A-P2-2 同类）：fail-loud 带恢复出口，
            # 不是裸 traceback。指数历史可重拉（非孤本），移走损坏文件即可重建。
            raise DataFetchError(
                f"指数缓存损坏且无法读取: {path.name}: {str(e)[:80]}。"
                f"修复：从快照恢复该文件（快照目录见 QUANT_SNAPSHOTS_ROOT），"
                f"或移走损坏文件后重跑 python scripts/prewarm_cache.py --index") from e
        last_date = cached["date"].max() if not cached.empty else None
        days_since = ((pd.Timestamp(end) - pd.Timestamp(last_date)).days
                      if last_date is not None else full_refresh_days + 1)
        if last_date is not None and days_since <= full_refresh_days and days_since >= 0:
            # 起点往前压 10 个日历日制造 ≥5 交易日重叠（与 get_stock_daily 同法）。
            # 原 last_date+1 起点构造性零重叠，被校验判失败 → 缓存过期 1 天必崩（P0-1）。
            inc_start = (pd.Timestamp(last_date) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
            if inc_start <= end:
                key = f"index_real_{index_name}"
                try:
                    new = _fetch_index_real_raw(code, inc_start, end)
                    if new is not None and not new.empty:
                        merged, reason = _append_daily_increment(cached, new)
                        _rev = None
                        if merged is None and _revisions_allowed(cfg):
                            merged, _rev = _accept_source_revisions(
                                cached, new, key, cache_dir)
                        if merged is None:
                            # 护栏留在写路径（绝不写未验证数据），读路径降级返回缓存
                            print(f"[WARN] 指数增量校验失败，降级返回缓存: {path.name} ({reason})；"
                                  f"受控处理: python scripts/cache_reconcile.py --key {key}",
                                  flush=True)
                            _mark_checked(path)
                            return cached
                        _atomic_write_parquet(path, merged)
                        if _rev:
                            _record_revisions(cache_dir, key, _rev)
                        return merged
                    _mark_checked(path)  # 无新数据，单独标记已检查
                    return cached
                except Exception as e:
                    # 网络/源故障（含"返回空"）：降级返回缓存，不中断回测。
                    # 原 except DataFetchError: raise 连空窗兜底都拦掉了（P0-1）。
                    print(f"[WARN] 指数增量拉取失败，降级返回缓存: {path.name}: {str(e)[:80]}",
                          flush=True)
                    _mark_checked(path)
                    return cached
            _mark_checked(path)
            return cached

    # 3) 全量路径：无缓存 / 超过 full_refresh_days（也用于刷新历史）。
    #    合并而非覆盖：cached 独有的更早历史（孤本）永不截断（P2-17）。
    key = f"index_real_{index_name}"
    try:
        df = _fetch_index_real_raw(code, start, end)
    except Exception as e:
        if path.exists():
            print(f"[WARN] 指数全量拉取失败，降级返回缓存: {path.name}: {str(e)[:80]}", flush=True)
            return pd.read_parquet(path)
        raise
    meta = None
    if path.exists():
        cached = pd.read_parquet(path)
        merged, meta = _merge_full_refresh(
            cached, df, "", key, cache_dir,
            allow_revisions=_revisions_allowed(cfg))
        if merged is None:
            print(f"[WARN] 指数全量无法安全接入缓存，降级返回缓存: {path.name} ({meta})；"
                  f"受控处理: python scripts/cache_reconcile.py --key {key}", flush=True)
            return cached
        df = merged
    _atomic_write_parquet(path, df)
    if isinstance(meta, dict) and meta.get("revisions"):
        _record_revisions(cache_dir, key, meta["revisions"])
        print(f"[WARN] {key} 指数全量接入接受了 {len(meta['revisions'])} 天源修订"
              f"（快照可回滚，日志 .revisions.json）", flush=True)
    return df


def get_stock_industry_map(read_only: bool = False) -> dict[str, str]:
    """
    获取 A 股 {股票代码: 申万一级行业名} 映射。
    用于行业中性化、行业暴露分析。

    数据源：akshare 申万一级行业指数（sw_index_first_info + index_component_sw）。
    申万源比东财稳定（东财 stock_board_industry_* 频繁被限流）。
    行业归属变化慢，缓存 30 天。
    返回: {symbol(6位): 行业名}，拉取失败的股票不含在内

    read_only: True = cache-only（命中即读、不拉网不写）；未命中直接失败。
    """
    cfg = _load_config()
    cache_dir = cfg.get("cache_dir", "data/cache")
    path = _cache_path(cache_dir, "industry_map_sw1")
    # 严格 cache-only（P1-4）：命中即读（忽略 30 天缓存期）、未命中 fail-loud
    if cfg.get("strict_cache"):
        if not path.exists():
            raise _snapshot.StrictCacheMiss(f"严格缓存模式：快照缺 {path.name}")
        df = pd.read_parquet(path)
        return dict(zip(df["symbol"].astype(str).str.zfill(6), df["industry"]))
    if path.exists():
        age = datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)
        if age <= timedelta(days=30) or read_only:
            df = pd.read_parquet(path)
            return dict(zip(df["symbol"].astype(str).str.zfill(6), df["industry"]))
    if read_only:
        raise _snapshot.StrictCacheMiss(
            f"只读模式缓存缺失: {path.name}（拒绝联网/写盘；修复：运行 python scripts/prewarm_cache.py --industry 预热后重跑）")

    import akshare as ak
    industry_map: dict[str, str] = {}
    try:
        boards = ak.sw_index_first_info()
    except Exception as e:
        raise DataFetchError(f"获取申万一级行业列表失败: {e}") from e

    failed_boards: list[str] = []
    for _, row in boards.iterrows():
        code = row["行业代码"]      # 如 801010.SI
        name = row["行业名称"]      # 如 农林牧渔
        sw_code = code.split(".")[0]
        try:
            cons = ak.index_component_sw(symbol=sw_code)
        except Exception:
            failed_boards.append(name)
            continue
        if cons is None or cons.empty:
            failed_boards.append(name)
            continue
        for sym in cons["证券代码"].astype(str).str.zfill(6):
            if sym not in industry_map:
                industry_map[sym] = name

    # 审计#16（2026-09-24 修）：部分板块拉取失败时不再无条件写 30 天缓存——
    # 缺行业股在行业中性化中被静默错配，空洞 map 一旦缓存将错一个月。
    # 失败 >20% 视为拉取不完整：报错走调用方失败路径（跳过中性化），不落缓存。
    if failed_boards:
        print(f"[WARN] 行业映射 {len(failed_boards)}/{len(boards)} 个板块拉取失败: "
              f"{failed_boards}", flush=True)
    if len(failed_boards) > len(boards) * 0.2 or not industry_map:
        raise DataFetchError(
            f"行业映射拉取不完整（{len(failed_boards)}/{len(boards)} 板块失败，"
            f"仅得 {len(industry_map)} 只），不写缓存")

    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_parquet(path, pd.DataFrame({"symbol": list(industry_map.keys()),
                                              "industry": list(industry_map.values())}))
    return industry_map


if __name__ == "__main__":
    # 自测：拉一支股票和一支期货
    print("拉取 A 股 000001 ...")
    s = get_stock_daily("000001")
    print(f"  行数={len(s)}  最新={s['date'].iloc[-1].date()}  close={s['close'].iloc[-1]}")

    print("拉取期货 RB0 ...")
    f = get_futures_daily("RB0")
    print(f"  行数={len(f)}  最新={f['date'].iloc[-1].date()}  close={f['close'].iloc[-1]}")
