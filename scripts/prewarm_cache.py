"""prewarm_cache.py — 数据预热入口（修复计划 Phase 11.2）。

所有 StrictCacheMiss（"只读模式缓存缺失"）报错的统一修复落点：
跑一遍本脚本补齐缓存，再重跑原训练/回测命令即可通过。

用法：
  python scripts/prewarm_cache.py                          # 全类型（按 config 发现链）
  python scripts/prewarm_cache.py --daily --index          # 只预热指定类型
  python scripts/prewarm_cache.py --config private/configs/config.yaml \
      --start 2016-11-24 --end 2026-11-26
  python scripts/prewarm_cache.py --minute --limit 50      # 分钟源限流敏感，可分批
  python scripts/prewarm_cache.py --minute --minute-freq 5 --minute-adjust qfq
                                                           # 分钟键含 freq/adjust，须与消费端一致

类型：--daily --minute --index --fundamental --industry --constituents --futures
覆盖 universe ∪ benchmark（config multifactor 段）∪ 期货品种（config futures 段）。

注意：--start 必须与生产训练/回测使用的缓存键 start 一致（键含 start），
默认取 config multifactor.ml_serving.train_start（serving 口径），否则预热的键与生产用的键不同。
幂等：已有新鲜缓存走 TTL 快路径直接跳过，可 cron 每日盘后跑。
失败清单落盘 reports/prewarm_failures_<时间戳>.txt；有失败退出码 1。
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


from jq_framework.config.loader import load_config, use_config
from jq_framework.data.fetchers import fetcher as F
from jq_framework.data.fetchers import fetcher_minute as FM
from jq_framework.data.fetchers import fetcher_futures as FF
from jq_framework.data.fetchers import fetcher_fundamental as FFund

ALL_TYPES = ["constituents", "daily", "minute", "index",
             "fundamental", "industry", "futures"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="配置文件路径（默认走发现链）")
    ap.add_argument("--start", default=None,
                    help="日线缓存键 start（默认 multifactor.ml_serving.train_start）")
    ap.add_argument("--end", default=None, help="指数及期货查询截止日（股票日线按最新窗口预热）")
    ap.add_argument("--adjust", default="qfq", help="日线复权类型（默认 qfq）")
    ap.add_argument("--minute-freq", default=None,
                    help="分钟频率（默认 config data.minute_freq，通常 5）")
    ap.add_argument("--minute-adjust", default=None,
                    help="分钟复权类型（默认 config data.minute_adjust，通常 qfq）")
    ap.add_argument("--universe", default=None, help="覆盖 universe 指数名")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 只（分批/冒烟）")
    for t in ALL_TYPES:
        ap.add_argument(f"--{t}", action="store_true", help=f"只预热{t}")
    args = ap.parse_args()

    with use_config(args.config):
        return _run(args)


def _run(args) -> int:
    cfg = load_config(args.config)
    data_cfg = F._load_config()  # 尊重 QUANT_CACHE_DIR/QUANT_STRICT_CACHE 环境覆盖
    bt = cfg.get("multifactor", {})
    types = [t for t in ALL_TYPES if getattr(args, t)] or ALL_TYPES
    cache_dirs = [data_cfg.get("cache_dir", "data/cache")]
    if "minute" in types:
        cache_dirs.append(data_cfg.get("cache_min_dir", "data/cache_min"))
    if data_cfg.get("strict_cache") or any(F._snapshot.is_snapshot_path(d) for d in cache_dirs):
        print("预热需要可写的活动缓存目录。请退出严格模式并将缓存目录指向活动数据。")
        return 1
    start = args.start or bt.get("ml_serving", {}).get("train_start") or "2016-11-24"
    end = args.end or datetime.now().strftime("%Y-%m-%d")
    universe = args.universe or bt.get("universe", "csi1000")
    benchmark = bt.get("benchmark", universe)
    index_names = sorted({universe, benchmark} & set(F.INDEX_SYMBOLS))

    print(f"[prewarm] 类型={','.join(types)} universe={universe} "
          f"start={start} end={end} adjust={args.adjust}")
    failures: list[tuple[str, str, str]] = []
    summary: dict[str, str] = {}

    def _record(kind: str, ident: str, e: Exception) -> None:
        failures.append((kind, ident, str(e)[:200]))

    # 1) 成分股（其余类型依赖它，始终先跑）
    symbols: list[str] = []
    if set(types) & {"daily", "minute", "fundamental", "constituents"}:
        try:
            symbols = F.get_index_constituents(universe)
            if benchmark != universe and benchmark in F.INDEX_SYMBOLS:
                symbols = sorted(set(symbols) | set(F.get_index_constituents(benchmark)))
            summary["constituents"] = f"{len(symbols)} 只"
        except Exception as e:
            _record("constituents", universe, e)
            summary["constituents"] = f"失败: {str(e)[:60]}"
    if args.limit > 0:
        symbols = symbols[:args.limit]
    if not symbols and any(t in types for t in ("daily", "minute", "fundamental")):
        print("[prewarm] ⚠️ 无成分股清单，股票类预热跳过（先修复 constituents）")

    # 2) 日线批量（自带覆盖率红线；预热语境下红线 raise 记为失败继续其余类型）
    if "daily" in types and symbols:
        try:
            ok = 0
            for i in range(0, len(symbols), 32):
                batch = F.get_batch_daily(symbols[i:i+32], start=start, adjust=args.adjust)
                for sym, df in batch.items():
                    if df.empty:
                        _record("daily", sym, Exception("返回空"))
                    else:
                        ok += 1
            summary["daily"] = f"{ok}/{len(symbols)} 成功"
        except Exception as e:
            _record("daily", "batch", e)
            summary["daily"] = f"失败: {str(e)[:80]}"

    # 3) 分钟批量（滚动窗 ~2 月，历史随每日预热积累——孤本靠持续预热攒出来）
    if "minute" in types and symbols:
        try:
            ok = 0
            for i in range(0, len(symbols), 32):
                batch = FM.get_batch_minute(
                    symbols[i:i+32], freq=str(args.minute_freq or data_cfg.get("minute_freq", "5")),
                    adjust=args.minute_adjust if args.minute_adjust is not None
                    else data_cfg.get("minute_adjust", "qfq"))
                for sym, df in batch.items():
                    if df.empty:
                        _record("minute", sym, Exception("返回空"))
                    else:
                        ok += 1
            summary["minute"] = f"{ok}/{len(symbols)} 成功"
        except Exception as e:
            _record("minute", "batch", e)
            summary["minute"] = f"失败: {str(e)[:80]}"

    # 4) 指数行情（原指数无预热入口的缺口在此补上）
    if "index" in types:
        ok = 0
        for name in index_names:
            try:
                df = F.get_index_real_daily(name, start=start, end=end)
                ok += 1 if not df.empty else 0
            except Exception as e:
                _record("index", name, e)
        summary["index"] = f"{ok}/{len(index_names)} 成功"

    # 5) 基本面（估值 + 财务指标；PIT 缓存）
    if "fundamental" in types and symbols:
        ok = 0
        for sym in symbols:
            try:
                FFund.get_valuation(sym)
                FFund.get_financial_indicator(sym)
                ok += 1
            except Exception as e:
                _record("fundamental", sym, e)
        summary["fundamental"] = f"{ok}/{len(symbols)} 成功"

    # 6) 行业映射
    if "industry" in types:
        try:
            m = F.get_stock_industry_map()
            summary["industry"] = f"{len(m)} 条映射"
        except Exception as e:
            _record("industry", "map", e)
            summary["industry"] = f"失败: {str(e)[:60]}"

    # 7) 期货（主连 + carry + built 自建换月 + 规则表；复审 C-P1-3：只预热主连
    #    会让 carry/built 的 StrictCacheMiss 修复指引"跑 --futures"变成死循环）
    if "futures" in types:
        fut = cfg.get("futures", {})
        fsyms = fut.get("symbols", [])
        built = str(fut.get("contract", "")) == "built"
        ok = 0
        for sym in fsyms:
            variety = sym.removesuffix("0")
            try:
                FF.get_futures_contract_daily(f"{variety}0", start=fut.get("start"),
                                              end=fut.get("end") or end)
                ok += 1
            except Exception as e:
                _record("futures", sym, e)
            try:
                FF.get_roll_yield_series(variety, start_day=fut.get("start"),
                                         end_day=fut.get("end") or end)
            except Exception as e:
                _record("futures", f"{sym}:carry", e)
            if built:
                try:
                    FF.build_contract_series(variety, start=fut.get("start"),
                                             end=fut.get("end") or end)
                except Exception as e:
                    _record("futures", f"{sym}:built", e)
        try:
            FF.get_futures_rules()
        except Exception as e:
            _record("futures", "rules", e)
        summary["futures"] = f"{ok}/{len(fsyms)} 主连成功" + ("（含 carry/built）" if fsyms else "")

    print("\n[prewarm] == 汇总 ==")
    for t in types:
        print(f"  {t}: {summary.get(t, '跳过')}")
    if failures:
        Path("reports").mkdir(exist_ok=True)
        mf = Path("reports") / f"prewarm_failures_{datetime.now():%Y%m%d_%H%M%S}.txt"
        mf.write_text("\n".join(f"{k}\t{i}\t{e}" for k, i, e in failures),
                      encoding="utf-8")
        print(f"[prewarm] ⚠️ {len(failures)} 项失败 → 明细 {mf}；"
              f"网络类失败重跑本脚本即可（幂等），持续失败查数据源")
        return 1
    print("[prewarm] ✅ 全部成功，可重跑原训练/回测命令")
    return 0


if __name__ == "__main__":
    sys.exit(main())
