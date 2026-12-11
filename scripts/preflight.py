"""preflight.py — 长任务启动前预检（修复计划 Phase 11.2）。

把"跑 3 小时后死在数据缺失"变成"启动前 10 秒告诉你缺什么、补的命令"。
只读检查，不拉网、不写缓存。

用法：
  python scripts/preflight.py --config private/configs/config.yaml \
      --start 2018-01-01 --end 2026-11-26 [--oos-start 2024-01-01]

检查项：
  1. 日线缓存覆盖率（对照 universe；键 stock_<sym>_<adjust>_<start>）
  2. 分钟缓存覆盖率（data/cache_min）
  3. 指数行情缓存
  4. oos_start 在数据范围内（超范围 = 空窗 KeyError 死路，提前拦截）
  5. ML artifact 新鲜度（ml_serving.max_age_days）
  6. 快照磁盘空间

输出"可跑 / 缺什么 / 补的命令"清单；有阻塞项退出码 1。
建议在启动长任务前手动运行本预检（当前未自动接入训练/回测入口）。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from jq_framework.config.loader import load_config, use_config
from jq_framework.data.fetchers import fetcher as F


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--start", default=None, help="回测/训练数据起点")
    ap.add_argument("--end", default=None, help="数据截止（默认今天）")
    ap.add_argument("--oos-start", default=None,
                    help="OOS 起点（默认读 config backtest.oos_start）")
    ap.add_argument("--adjust", default="qfq")
    ap.add_argument("--min-coverage", type=float, default=None,
                    help="覆盖率红线（默认 config data.min_batch_coverage=0.95）")
    args = ap.parse_args()

    with use_config(args.config):
        return _run(args)


def _run(args) -> int:
    cfg = load_config(args.config)
    data_cfg = F._load_config()  # 尊重 QUANT_CACHE_DIR/QUANT_STRICT_CACHE 环境覆盖
    mf = cfg.get("multifactor", {})
    bt = mf.get("backtest", {})
    ms = mf.get("ml_serving", {})
    cache_dir = ROOT / data_cfg.get("cache_dir", "data/cache")
    cache_min = ROOT / data_cfg.get("cache_min_dir", "data/cache_min")
    start = args.start or bt.get("start") or "2018-01-01"
    end = args.end or datetime.now().strftime("%Y-%m-%d")
    # 显式 --start 优先（复审 C-P2-5）：用户指定起点时检查的就是那个键，
    # 不能被 serving train_start 静默顶掉（否则查了另一把键，绿灯是假的）。
    key_start = args.start or ms.get("train_start") or start
    universe = mf.get("universe", "csi1000")
    threshold = (args.min_coverage if args.min_coverage is not None
                 else float(data_cfg.get("min_batch_coverage", 0.95)))

    blockers: list[str] = []
    warns: list[str] = []
    print(f"[preflight] universe={universe} 数据区间=[{start}, {end}] "
          f"日线键 start={key_start}")

    # 成分股清单（只读缓存；缺失本身是阻塞项）
    symbols: list[str] = []
    try:
        symbols = F.get_index_constituents(universe, read_only=True)
    except Exception as e:
        blockers.append(f"成分股缓存缺失: {str(e)[:80]} → "
                        f"python scripts/prewarm_cache.py --constituents")

    # 1) 日线覆盖率
    if symbols:
        missing, stale = [], []
        for sym in symbols:
            p = cache_dir / f"stock_{sym}_{args.adjust}_{key_start}.parquet"
            if not p.exists():
                missing.append(sym)
                continue
            try:
                d = pd.read_parquet(p, columns=["date"])["date"]
                if d.empty or pd.Timestamp(d.max()) < pd.Timestamp(end) - pd.Timedelta(days=7):
                    stale.append(sym)
            except Exception:
                missing.append(sym)
        cov = 1 - len(missing) / len(symbols)
        print(f"  日线: {len(symbols) - len(missing)}/{len(symbols)} 有缓存"
              f"（覆盖率 {cov:.1%}），滞后>7天 {len(stale)} 只")
        if cov < threshold:
            blockers.append(
                f"日线覆盖率 {cov:.1%} < 红线 {threshold:.0%}，缺 {len(missing)} 只"
                f"（如 {','.join(missing[:5])}）→ python scripts/prewarm_cache.py "
                f"--daily --start {key_start} --adjust '{args.adjust}'")
        elif missing or stale:
            warns.append(f"日线 {len(missing)} 缺 / {len(stale)} 滞后 → "
                         f"python scripts/prewarm_cache.py --daily "
                         f"--start {key_start} --adjust '{args.adjust}'")

    # 2) 分钟覆盖率（盘中过滤用；缺失=过滤静默放行，必须可见）
    if symbols:
        freq = str(data_cfg.get("minute_freq", "5"))
        adj = data_cfg.get("minute_adjust", "qfq")
        have = sum(1 for sym in symbols
                   if (cache_min / f"stock_min_{sym}_{freq}_{adj}.parquet").exists())
        cov = have / len(symbols)
        print(f"  分钟: {have}/{len(symbols)} 有缓存（覆盖率 {cov:.1%}）")
        if cov < threshold:
            warns.append(f"分钟覆盖率 {cov:.1%} < {threshold:.0%}（盘中过滤将大面积"
                         f"放行）→ python scripts/prewarm_cache.py --minute "
                         f"--minute-freq {freq} --minute-adjust '{adj}'")

    # 3) 指数缓存
    for name in sorted({universe, mf.get("benchmark", universe)} & set(F.INDEX_SYMBOLS)):
        p = cache_dir / f"index_real_{name}.parquet"
        if not p.exists():
            blockers.append(f"指数缓存缺失 index_real_{name} → "
                            f"python scripts/prewarm_cache.py --index")

    # 4) oos_start 范围（P1-6 空窗死路提前拦截；作用域=股票，期货读 futures.start）
    oos_src = ("--oos-start 参数" if args.oos_start else
               "multifactor.backtest.oos_start" if bt.get("oos_start") else
               "multifactor.walk_forward.oos_start")
    oos = args.oos_start or bt.get("oos_start") or mf.get("walk_forward", {}).get("oos_start")
    if oos:
        ref = cache_dir / f"index_real_{universe}.parquet"
        if ref.exists():
            d = pd.read_parquet(ref, columns=["date"])["date"]
            lo, hi = pd.Timestamp(d.min()), pd.Timestamp(d.max())
            o = pd.Timestamp(oos)
            print(f"  oos_start={oos}（来源 {oos_src}；数据范围 [{lo.date()}, {hi.date()}]，股票作用域）")
            if o > hi or o < lo:
                fix = ("调整 --oos-start" if args.oos_start else f"改配置 {oos_src}")
                blockers.append(
                    f"oos_start={oos}（{oos_src}）超出数据范围 [{lo.date()}, {hi.date()}]"
                    f" → {fix} 到范围内（期货侧不读此键）")
            elif o > pd.Timestamp(end):
                blockers.append(f"oos_start={oos} 晚于 --end={end} → {oos_src} 改到 {end} 之前或改 --end")

    # 5) ML artifact 新鲜度（serving 用；训练/纯规则回测可忽略）
    if ms.get("models_dir"):
        try:
            from jq_framework.signals.ml_model_store import latest_artifact_dir
            d = latest_artifact_dir(ms["models_dir"], int(ms.get("horizon", 10)))
            if d is None:
                warns.append(f"无 ML artifact（{ms['models_dir']}）→ "
                             f"python private/experiments/train_ml_daily.py")
            else:
                import re
                # 目录名 ml_h{h}_{YYYYMMDD}[_重训时间戳]：日期在前缀后而非结尾，
                # 用 $ 锚定会在同日重训（带后缀）时静默跳过新鲜度检查（复审 C-P2-7）
                m = re.match(r"ml_h\d+_(\d{8})", d.name)
                if m:
                    age = (datetime.now() - datetime.strptime(m.group(1), "%Y%m%d")).days
                    max_age = int(ms.get("max_age_days", 25))
                    print(f"  ML artifact: {d.name}（{age} 天前，上限 {max_age}）")
                    if age > max_age:
                        warns.append(f"artifact 超龄 {age}>{max_age} 天 → "
                                     f"python private/experiments/train_ml_daily.py --force")
                else:
                    warns.append(f"artifact 目录名不含可解析日期: {d.name}（无法检查新鲜度）")
        except Exception as e:
            warns.append(f"artifact 检查失败: {str(e)[:60]}")

    # 6) 快照磁盘空间（写时复制硬链接，改写日需要增量空间）
    try:
        usage = shutil.disk_usage(ROOT)
        free_gb = usage.free / 1e9
        print(f"  磁盘剩余: {free_gb:.1f} GB")
        if free_gb < 5:
            warns.append(f"磁盘剩余 {free_gb:.1f}GB < 5GB，快照屏障可能失败 → "
                         f"清理旧快照: python scripts/snapshot.py gc")
    except OSError:
        pass

    print("\n[preflight] == 结论 ==")
    for w in warns:
        print(f"  ⚠️ {w}")
    if blockers:
        for b in blockers:
            print(f"  ❌ {b}")
        print("  → 按上述命令补齐后重跑本预检；全绿再启动长任务")
        return 1
    print("  ✅ 可跑" + ("（带上述警告，结果需留意降级项）" if warns else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())