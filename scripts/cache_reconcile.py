"""cache_reconcile.py — 缓存对账工具（P0 恢复通道，修复计划 Phase 7）。

所有"拒绝覆盖历史"的报错都指向这里。原则：**绝不删缓存**——孤本历史
（退市股日线/滚动窗外的分钟/到期期货合约）一旦删除无法重拉。

用法：
  python scripts/cache_reconcile.py --key stock_000001_qfq_2016-11-24   # 只读诊断
  python scripts/cache_reconcile.py --key ... --apply-revisions         # 接受源修订（T3）
  python scripts/cache_reconcile.py --key ... --rebase                  # 显式全量重锚（T2）
  python scripts/cache_reconcile.py --list-revisions                    # 修订/桥接日志

键格式自动识别：
  stock_<sym>_<qfq|hfq|>_<start>   日线（data/cache）
  stock_min_<sym>_<freq>_<adjust>  分钟（data/cache_min）
  index_real_<name>                指数（data/cache）
  futures_<symbol>                 期货合约/主连（data/cache）

安全：所有写操作前先 snapshot.freeze（可回滚），打印将影响的行数；
--yes 才跳过交互确认。无法解释的差异只报告不落盘，退出码非 0。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd

from jq_framework.data.fetchers import fetcher as F
from jq_framework.data.fetchers import fetcher_minute as FM
from jq_framework.data.fetchers import fetcher_futures as FF
from jq_framework.data.fetchers import snapshot as _snapshot


def _resolve_key(key: str):
    """识别键 → (cache_dir, fetch_fresh, adjust)。fetch_fresh() 拉源端最新全量。"""
    cfg = F._load_config()
    cache_dir = cfg.get("cache_dir", "data/cache")
    today = pd.Timestamp.now().strftime("%Y-%m-%d")

    m = re.fullmatch(r"stock_(\d{6})_(qfq|hfq|)_(\d{4}-\d{2}-\d{2})", key)
    if m:
        sym, adjust, start = m.groups()
        return cache_dir, (lambda: F._fetch_stock_daily_raw(sym, start, today, adjust)), adjust
    m = re.fullmatch(r"stock_min_(\d{6})_(\d+)_(qfq|hfq|)", key)
    if m:
        sym, freq, adjust = m.groups()
        return (cfg.get("cache_min_dir", "data/cache_min"),
                lambda: FM._fetch_stock_minute_raw(sym, freq, adjust), adjust)
    m = re.fullmatch(r"index_real_(\w+)", key)
    if m:
        name = m.group(1)
        code = F.INDEX_SYMBOLS.get(name)
        if code is None:
            raise SystemExit(f"未知指数: {name}，可选: {list(F.INDEX_SYMBOLS)}")
        return cache_dir, (lambda: F._fetch_index_real_raw(code, "2015-01-01", today)), ""
    m = re.fullmatch(r"futures_(\w+)", key)
    if m:
        sym = m.group(1)
        return cache_dir, (lambda: FF._fetch_contract_daily_raw(sym, None, None)), ""
    raise SystemExit(
        f"无法识别缓存键: {key}\n"
        "支持: stock_<sym>_<qfq|hfq|>_<start> / stock_min_<sym>_<freq>_<adjust> / "
        "index_real_<name> / futures_<symbol>")


def _resolve_key_start(key: str) -> str:
    """从日线键提取 start（给拒绝消息里的可执行预热命令用）。"""
    m = re.fullmatch(r"stock_\d{6}_(?:qfq|hfq|)_(\d{4}-\d{2}-\d{2})", key)
    return m.group(1) if m else "<起始日>"


def _diff_report(cached: pd.DataFrame, fresh: pd.DataFrame, adjust: str, key: str,
                 cache_dir: str) -> dict:
    """只读诊断：重叠区差异分类 + 孤本规模。不写任何文件。"""
    old = cached.copy()
    new = fresh.copy()
    old["date"] = pd.to_datetime(old["date"])
    new["date"] = pd.to_datetime(new["date"])
    common = sorted(set(old["date"]) & set(new["date"]))
    orphan_old = old[~old["date"].isin(set(new["date"]))]
    earlier = orphan_old[orphan_old["date"] < new["date"].min()] if not new.empty else orphan_old
    report = {
        "cached_rows": len(old), "fresh_rows": len(new), "overlap_n": len(common),
        "cached_only_rows": len(orphan_old),
        "cached_only_earlier_rows": len(earlier),
        "changed": [], "classification": "unknown",
    }
    if not common:
        report["classification"] = "no_overlap"
        return report
    cols = [c for c in old.columns if c != "date" and c in new.columns]
    oc = old.set_index("date").loc[common, cols]
    nc = new.set_index("date").loc[common, cols]
    for d in common:
        row_changes = {}
        for c in cols:
            ov, nv = oc.at[d, c], nc.at[d, c]
            if not (pd.isna(ov) and pd.isna(nv)) and ov != nv:
                row_changes[c] = (ov, nv)
        if row_changes:
            report["changed"].append((str(pd.Timestamp(d).date()), row_changes))
    if not report["changed"]:
        report["classification"] = "T1_identical"
        return report
    if adjust in ("qfq", "hfq"):
        merged, meta = F._bridge_adjusted_increment(
            old, new[new["date"] >= old["date"].min()], adjust)
        if merged is not None:
            report["classification"] = "T2_stable_reanchor"
            report["bridge"] = meta
            return report
    report["classification"] = "T3_revision_candidate"
    return report


def _print_report(rep: dict, key: str) -> None:
    print(f"\n== 对账诊断: {key} ==")
    print(f"缓存 {rep['cached_rows']} 行 / 源端 {rep['fresh_rows']} 行 / "
          f"重叠 {rep['overlap_n']} 天")
    print(f"缓存独有 {rep['cached_only_rows']} 行（其中更早孤本 "
          f"{rep['cached_only_earlier_rows']} 行——任何操作都不会删除）")
    cls = rep["classification"]
    label = {
        "T1_identical": "T1 恒等：重叠区逐位一致，可安全追加（重跑原命令即可）",
        "T2_stable_reanchor": "T2 稳定比例重锚：复权基准整体变化，用 --rebase 换算接入",
        "T3_revision_candidate": "T3 源修订候选：个别值变化，核查后用 --apply-revisions 接受",
        "no_overlap": "无重叠：源端窗口与缓存不相交（分钟滚动窗常见），请人工核查",
        "unknown": "无法解释：请人工核查数据源",
    }.get(cls, cls)
    print(f"判定: {label}")
    if "bridge" in rep:
        b = rep["bridge"]
        print(f"  桥接比例 old/new = {b['bridge_old_over_new']:.8f}，"
              f"最大相对偏差 {b['max_relative_error']:.2e}")
    if rep["changed"]:
        print(f"变化 bar 数: {len(rep['changed'])}（前 20 条）:")
        for d, ch in rep["changed"][:20]:
            detail = ", ".join(f"{c}: {ov} → {nv}" for c, (ov, nv) in ch.items())
            print(f"  {d}  {detail}")


def _confirm(msg: str, yes: bool) -> bool:
    if yes:
        return True
    try:
        return input(f"{msg} [y/N] ").strip().lower() == "y"
    except EOFError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key", help="缓存键（不含 .parquet）")
    ap.add_argument("--apply-revisions", action="store_true",
                    help="接受源修订（T3）：快照→接受新值→修订日志，孤本历史保留")
    ap.add_argument("--rebase", action="store_true",
                    help="显式全量重锚（T2）：快照→全量拉取→桥接换算→桥接日志")
    ap.add_argument("--list-revisions", action="store_true",
                    help="列出全部修订/桥接日志")
    ap.add_argument("--yes", action="store_true", help="跳过交互确认")
    args = ap.parse_args()

    cfg = F._load_config()
    if args.list_revisions:
        for cd in (cfg.get("cache_dir", "data/cache"),
                   cfg.get("cache_min_dir", "data/cache_min")):
            for fname, title in ((F._REVISION_FILE, "源修订日志"),
                                 (F._BRIDGE_FILE, "复权桥接日志")):
                p = ROOT / cd / fname
                print(f"\n== {title}: {p} ==")
                if not p.exists():
                    print("（无记录）")
                    continue
                records = json.loads(p.read_text(encoding="utf-8"))
                for k, v in records.items():
                    n = len(v) if isinstance(v, list) else 1
                    print(f"  {k}: {n} 条")
                    print("    " + json.dumps(v[-1] if isinstance(v, list) else v,
                                              ensure_ascii=False, default=str)[:400])
        return 0

    if not args.key:
        ap.error("需要 --key（或 --list-revisions）")
    key = args.key.removesuffix(".parquet")
    cache_dir, fetch_fresh, adjust = _resolve_key(key)
    path = F._cache_path(cache_dir, key)
    if not path.exists():
        print(f"缓存不存在: {path}（若为预热缺失，运行 python scripts/prewarm_cache.py）")
        return 1
    if (args.apply_revisions or args.rebase) and (cfg.get("strict_cache") or _snapshot.is_snapshot_path(path)):
        print("冻结快照或严格缓存模式只支持只读诊断")
        return 1
    cached = pd.read_parquet(path)
    # 源端拉取失败要给人话出口，不是裸 traceback（复审 C-P2-1）：退市股/到期合约
    # 源端可能已下架，此时孤本仍在缓存里——诊断做不了但数据没有危险。
    try:
        fresh = fetch_fresh()
    except Exception as e:
        print(f"源端拉取失败，无法对账: {str(e)[:200]}\n"
              f"缓存 {path.name} 未动（孤本安全）。若为退市/到期标的，源端已无数据属正常，"
              f"保留缓存即可；若为网络/限流，稍后重试本命令。")
        return 1
    rep = _diff_report(cached, fresh, adjust, key, cache_dir)
    _print_report(rep, key)

    if not (args.apply_revisions or args.rebase):
        return 0 if rep["classification"] in ("T1_identical", "T2_stable_reanchor",
                                              "T3_revision_candidate") else 1

    if args.apply_revisions and args.rebase:
        ap.error("--apply-revisions 与 --rebase 互斥")

    # raw 原始基准（adjust=""，键 stock_<sym>__<start>）：只增不改，写盘内容护栏
    # 必拒任何改值/回填——apply/rebase 在此如实拒绝（复审 C-P2-2），不给出必撞死
    # 的操作指引。
    is_raw_stock = (adjust == "" and key.startswith("stock_")
                    and not key.startswith("stock_min_"))
    if is_raw_stock:
        print("raw 原始基准键不支持 --apply-revisions / --rebase（只增不改，写盘护栏必拒）。\n"
              "上面的只读诊断可用于核对源端变化；确需接入源端修正后的历史，请用独立缓存目录重建：\n"
              f"  QUANT_CACHE_DIR=<新目录> python scripts/prewarm_cache.py --daily "
              f"--start {_resolve_key_start(key)} --adjust ''\n"
              "本缓存孤本保持不动。")
        return 1

    if args.apply_revisions:
        # 分类门（复审 C-P1-1）：apply 只服务 T3。T2 稳定比例是复权基准变化，
        # 逐 bar 当"源修订"接受会把新旧两种基准混进同一序列（价格不连续）。
        cls = rep["classification"]
        if cls != "T3_revision_candidate":
            hint = {
                "T1_identical": "重叠区无差异，无需操作——重跑原命令即可",
                "T2_stable_reanchor": "这是 T2 复权基准重锚，不是源修订：请改用 --rebase 桥接换算",
                "no_overlap": "无重叠无法判定，禁止盲改：请人工核查数据源窗口",
                "unknown": "差异无法解释，禁止盲改：请人工核查数据源",
            }.get(cls, "请人工核查")
            print(f"拒绝 --apply-revisions：判定为 {cls}。{hint}")
            return 1
        # T3 规模门（与 fetcher._merge_full_refresh 同口径，复审 A-P2-4）：
        # 过半重叠 bar 被改 = 方法论级历史重写，不是个别值纠错。
        n_changed = len(rep["changed"])
        if n_changed > max(1, rep["overlap_n"] // 2):
            print(f"拒绝 --apply-revisions：{n_changed}/{rep['overlap_n']} 重叠 bar 被改，"
                  "属源端大规模历史重写（非个别值纠错）。\n"
                  "请人工核查数据源；确需采用新口径请用独立缓存目录重建"
                  "（QUANT_CACHE_DIR=<新目录> 重跑预热），勿改本缓存孤本。")
            return 1
        if fresh is None or fresh.empty:
            print("源端返回空，拒绝操作（绝不用空覆盖孤本）")
            return 1
        if not _confirm(f"将接受 {n_changed} 个 bar 的源修订（快照可回滚，"
                        f"孤本 {rep['cached_only_rows']} 行保留）", args.yes):
            print("已取消")
            return 1
        merged, revisions = F._accept_source_revisions(cached, fresh, key, cache_dir)
        if merged is None:
            print("无法安全合并（空/缺列/重复日期/快照失败），未写盘")
            return 1
        F._atomic_write_parquet(path, merged)
        # 审计日志在写盘成功后落（复审 C-P1-2）：_accept_source_revisions 只算不记，
        # 这里若不落，接受的修订就没有 old→new 审计痕。
        if revisions:
            F._record_revisions(cache_dir, key, revisions)
        print(f"✅ 已接受 {len(revisions)} 天修订并写盘：{len(cached)} → {len(merged)} 行；"
              f"日志 {cache_dir}/{F._REVISION_FILE}；重跑原命令即可通过")
        return 0

    # --rebase：全量重锚（T2 换算），禁止实现成"删缓存重拉"
    if fresh is None or fresh.empty:
        print("源端返回空，拒绝重锚（绝不用空覆盖孤本）")
        return 1
    if not _confirm(f"将全量重锚 {key}（快照可回滚，孤本 "
                    f"{rep['cached_only_earlier_rows']} 行保留）", args.yes):
        print("已取消")
        return 1
    snap_id = _snapshot.freeze(cache_dir, reason=f"rebase:{key}")
    print(f"快照: {snap_id}")
    merged, meta = F._merge_full_refresh(cached, fresh, adjust, key, cache_dir,
                                         allow_revisions=False)
    if merged is None:
        print(f"重锚失败（{meta}）：差异不是稳定比例。请先跑只读诊断确认分类——"
              f"T3 个别值修订用 --apply-revisions；大规模历史重写/无法解释的差异"
              f"须人工核查（必要时独立缓存目录重建）。缓存未动。")
        return 1
    F._atomic_write_parquet(path, merged)
    if isinstance(meta, dict) and "bridge_old_over_new" in meta:
        F._record_bridge(cache_dir, key, meta)
    if key.startswith("stock_") and not key.startswith("stock_min_"):
        F._record_anchor(cache_dir, key)
    print(f"✅ 重锚完成：{len(cached)} → {len(merged)} 行；重跑原命令即可通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())