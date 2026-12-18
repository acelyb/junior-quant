"""按服务窗口监控历史模型的样本外 Rank IC。

只在前瞻标签已到期后评估。按日计算模型分数和未来收益的秩相关，
再求服务窗口均值。参考分布排除最近的滚动窗口，以免阈值受待检数据影响。
有效历史不足时只记录。模型契约和样本口径决定哪些记录能用于比较。

- 特征矩阵与评分端一致，缺失值按当日截面列均值填充。
- 标签由预测跨度内的收盘收益构造。
- 截面以调用者提供的有效标的为准。
- artifact 因子装配契约 vs 当前 config 不一致 → 该行 status=contract_mismatch、ic 置空
  （旧 artifact 不能用新因子集忠实评估；不进参考分布、不触发门）

配置项包括 enabled、k_rolling、min_rows_arm 和 csv_path。
在训练成功后、保存模型前调用。

    from jq_framework.signals.ic_redline import evaluate_oos_ic
    gate = evaluate_oos_ic(models_dir=..., horizon=..., valid=..., all_dates=...,
                           factors=..., series_caches=..., cfg=cfg)
    if gate["fired"]:
        return 1   # 不落盘，保旧 artifact，人工核查 reports/signal_health.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CSV = ROOT / "reports" / "signal_health.csv"
_COLUMNS = ["eval_date", "artifact", "serving_start", "serving_end", "n_dates",
            "n_syms_med", "ic_mean", "ic_std", "status", "armed", "rolling_k",
            "p5_ref", "fired"]

# 与新鲜度红线同级的最低截面规模：不足则该评分日不进 IC（截面太小 Spearman 无意义）
_MIN_CROSS_SECTION = 30


def _artifact_dirs(models_dir: str, horizon: int) -> list[Path]:
    """按 data_end 日期排序的全部 artifact 目录（ml_h{horizon}_YYYYMMDD）。"""
    root = Path(models_dir) if Path(models_dir).is_absolute() else ROOT / models_dir
    if not root.exists():
        return []
    prefix = f"ml_h{int(horizon)}_"
    return sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith(prefix))


def _load_artifact(d: Path):
    """加载指定 artifact 目录（文件约定与 ml_model_store.load_model_artifact 一致，
    但按目录直取、不做新鲜度/契约拦截——契约由调用方按评估需要单独判）。"""
    import lightgbm as lgb

    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if meta.get("ensemble"):
        from jq_framework.backtest.walk_forward import _SeedEnsemble
        members = [lgb.Booster(model_file=str(d / f"model_s{s}.txt"))
                   for s in meta["seeds"]]
        model = _SeedEnsemble(members, list(meta["seeds"]))
    else:
        model = lgb.Booster(model_file=str(d / "model.txt"))
    return model, meta


def _date_pos(all_dates: list, target) -> int:
    """target 在交易日轴上的位置（bisect，允许 target 不在轴上时取左邻）。"""
    arr = pd.DatetimeIndex(pd.Timestamp(x) for x in all_dates)
    return int(arr.searchsorted(pd.Timestamp(target)))


def _evaluated_artifacts(csv_path: Path) -> set[str]:
    """signal_health.csv 里已有行的 artifact 目录名（幂等键：一个 artifact 一行）。"""
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {r.get("artifact", "") for r in csv.DictReader(f)}


def _serving_window_ics(valid: dict, all_dates: list, span: list,
                        factors: list, model, feature_names: list,
                        series_caches: dict, horizon: int) -> tuple[list[float], int]:
    """对服务窗 span 内每个评分日算截面 Spearman IC。返回 (ics, 截面规模中位数)。

    逐日截面构造镜像 walk_forward._build_train_xy 的采样日切片（含 date 行、iloc[:pos+1]），
    预测走 composite_score_ml（=信号侧同款），标签走 _future_return（=训练标签同款）。
    """
    from jq_framework.factors.composite_ml import composite_score_ml
    from jq_framework.factors.ic import _future_return

    sym_data = {s: df.set_index("date") for s, df in valid.items() if not df.empty}
    ics, nsyms = [], []
    for u in span:
        current = {}
        for sym, d in sym_data.items():
            pos = int(np.searchsorted(d.index.values, np.datetime64(u)))
            if pos < len(d) and d.index[pos] == u:
                current[sym] = d.iloc[:pos + 1]
        if len(current) < _MIN_CROSS_SECTION:
            continue
        score = composite_score_ml(current, factors, model, feature_names,
                                   series_caches=series_caches)
        if score.empty:
            continue
        frs = {}
        for sym, d in sym_data.items():
            if sym not in current:
                continue
            closes = d["close"]
            pos = int(np.searchsorted(closes.index.values, np.datetime64(u)))
            fr = _future_return(closes.index, closes, pos, horizon)
            if fr is not None and np.isfinite(fr):
                frs[sym] = fr
        common = [s for s in score.index
                  if s in frs and np.isfinite(score.get(s, np.nan))]
        if len(common) < _MIN_CROSS_SECTION:
            continue
        ic = stats.spearmanr(score[common].values,
                             np.array([frs[s] for s in common])).statistic
        if np.isfinite(ic):
            ics.append(float(ic))
            nsyms.append(len(common))
    return ics, int(np.median(nsyms)) if nsyms else 0


def redline_gate(rows: list[dict], k_rolling: int, min_rows_arm: int) -> dict:
    """纯门逻辑（可单测）：rows=signal_health 全量行（status=ok 且 ic_mean 非 NaN 才有效）。

    参考分布 = 滚动窗**之前**的历史行（剔除最近 k_rolling 行——近期读数同时出现在两侧
    会把 P5 拉向自己、门自我抵消；参考须是先验）。armed=False 时 fired 恒 False。
    返回 {armed, fired, rolling_k, p5_ref, n_ref}。
    """
    def _val(r):
        try:
            v = float(r.get("ic_mean", ""))
        except (TypeError, ValueError):
            return None
        return v if (v is not None and np.isfinite(v)) else None

    vals = [v for r in rows if r.get("status") == "ok" for v in [_val(r)] if v is not None]
    ref = vals[:-k_rolling] if len(vals) > k_rolling else []
    if len(ref) < min_rows_arm:
        return {"armed": False, "fired": False, "rolling_k": None,
                "p5_ref": None, "n_ref": len(ref)}
    p5 = float(np.percentile(ref, 5))
    rolling = float(np.mean(vals[-k_rolling:]))
    return {"armed": True, "fired": bool(rolling < p5),
            "rolling_k": rolling, "p5_ref": p5, "n_ref": len(ref)}


def evaluate_oos_ic(models_dir: str, horizon: int, valid: dict, all_dates: list,
                    factors: list, series_caches: dict, cfg: dict | None = None,
                    k_rolling: int = 6, min_rows_arm: int = 8,
                    health_csv: str | Path | None = None, verbose: bool = True) -> dict:
    """回溯评估全部"结果已完整且未评过"的 artifact 服务窗口，追加 signal_health.csv。

    在训练完成后、save_model_artifact 前调用（fired → 调用方
    exit 1 不落盘）。factors/series_caches 复用重训现场（零额外装配成本）。
    返回门状态 dict（含本次评估行数与 fired）。
    """
    # config 覆盖（ml_serving.ic_redline 块；缺省走参数默认值）
    if cfg is not None:
        icc = ((cfg.get("multifactor", {}) or {}).get("ml_serving", {}) or {}) \
            .get("ic_redline", {}) or {}
        if icc.get("enabled") is False:
            if verbose:
                print("[ic_redline] config 已禁用（ml_serving.ic_redline.enabled=false）",
                      flush=True)
            return {"fired": False, "armed": False, "disabled": True, "n_new_rows": 0}
        k_rolling = int(icc.get("k_rolling", k_rolling))
        min_rows_arm = int(icc.get("min_rows_arm", min_rows_arm))
        health_csv = icc.get("csv_path") or health_csv
    csv_path = Path(health_csv) if health_csv else DEFAULT_CSV
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path

    n_end = len(all_dates)
    end_t = all_dates[-1]
    evaluated = _evaluated_artifacts(csv_path)
    dirs = _artifact_dirs(models_dir, horizon)
    new_rows = []

    # 相邻 artifact 对 (A,B)：A 的服务窗 = (A.data_end, B.data_end]。最后一份 artifact
    # 的服务窗延伸到"现在"、结果未完整，不评——只评闭合窗。
    for a_dir, b_dir in zip(dirs, dirs[1:]):
        if a_dir.name in evaluated:
            continue
        a_meta = json.loads((a_dir / "meta.json").read_text(encoding="utf-8"))
        a_data_end = pd.Timestamp(a_meta["data_end"])
        b_meta = json.loads((b_dir / "meta.json").read_text(encoding="utf-8"))
        b_data_end = pd.Timestamp(b_meta["data_end"])

        # 结果完整性：服务窗末 + horizon 个交易日须已过去（全局轴判，逐标的仍按各自
        # 日历 NaN 过滤）
        pos_b = _date_pos(all_dates, b_data_end)
        if pos_b + horizon >= n_end:
            continue  # 尚未完整，留给后续重训追评

        # 服务窗交易日序列（全局轴 (a_end, b_end]）
        pos_a = _date_pos(all_dates, a_data_end)
        span = [all_dates[i] for i in range(pos_a + 1, pos_b + 1)]
        if len(span) < 3:
            row = {"eval_date": str(pd.Timestamp(end_t).date()), "artifact": a_dir.name,
                   "serving_start": str((a_data_end + pd.Timedelta(days=1)).date()),
                   "serving_end": str(b_data_end.date()), "n_dates": len(span),
                   "n_syms_med": 0, "ic_mean": "", "ic_std": "",
                   "status": "insufficient_span"}
            new_rows.append(row)
            if verbose:
                print(f"[ic_redline] {a_dir.name}: 服务窗仅 {len(span)} 日，记行不评",
                      flush=True)
            continue

        # 因子装配契约：旧 artifact 只能用与其训练时一致的因子集评估
        status, ics, nsyms = "ok", [], 0
        if cfg is not None:
            from jq_framework.signals.ml_model_store import (
                _canonical, _factor_spec_list, resolve_serving_universe)
            if _canonical(_factor_spec_list(cfg)) != _canonical(a_meta.get("factor_specs", [])):
                status = "contract_mismatch"
            # 复审 B-P2-6：specs 门只比特征**身份**；换池/中性化开关改的是特征
            # **值**——用当前装配评旧 artifact 的 IC 会量到偏斜语义（与加载门
            # 1b/1c 同口径）。universe 未记录（旧训练器）按同池放行。
            meta_u = a_meta.get("universe")
            if (status == "ok" and meta_u is not None
                    and str(meta_u) != str(resolve_serving_universe(cfg))):
                status = "contract_mismatch"
            cur_neutral = bool(cfg.get("multifactor", {}).get("industry_neutral", False))
            if status == "ok" and bool(a_meta.get("industry_neutral")) != cur_neutral:
                status = "contract_mismatch"
        if status == "ok":
            model, _ = _load_artifact(a_dir)
            feature_names = a_meta.get("feature_names") or \
                [f.name for f, _ in factors]
            ics, nsyms = _serving_window_ics(valid, all_dates, span, factors, model,
                                             feature_names, series_caches, horizon)
            if len(ics) < 3:
                status = "insufficient_dates"

        if status == "ok":
            row = {"eval_date": str(pd.Timestamp(end_t).date()), "artifact": a_dir.name,
                   "serving_start": str(pd.Timestamp(span[0]).date()),
                   "serving_end": str(pd.Timestamp(span[-1]).date()), "n_dates": len(ics),
                   "n_syms_med": nsyms,
                   "ic_mean": f"{float(np.mean(ics)):.6f}",
                   "ic_std": f"{float(np.std(ics, ddof=1)):.6f}" if len(ics) > 1 else "",
                   "status": "ok"}
            if verbose:
                print(f"[ic_redline] {a_dir.name}: 服务窗 {row['serving_start']}→"
                      f"{row['serving_end']} n={len(ics)} IC均值={row['ic_mean']}",
                      flush=True)
        else:
            row = {"eval_date": str(pd.Timestamp(end_t).date()), "artifact": a_dir.name,
                   "serving_start": str(pd.Timestamp(span[0]).date()),
                   "serving_end": str(pd.Timestamp(span[-1]).date()),
                   "n_dates": len(ics), "n_syms_med": nsyms,
                   "ic_mean": "", "ic_std": "", "status": status}
            if verbose:
                print(f"[ic_redline] {a_dir.name}: status={status}（记行不进参考分布）",
                      flush=True)
        new_rows.append(row)

    # 追加落盘（append 语义，文件不存在则带表头新建）
    if new_rows:
        exists = csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=_COLUMNS)
            if not exists:
                w.writeheader()
            for r in new_rows:
                w.writerow({k: r.get(k, "") for k in _COLUMNS})
    elif not csv_path.exists():
        # 无新行（首份 artifact 尚无闭合服务窗）也建表头文件：让引导期在
        # reports/ 下可见（运维可分辨"未开始积累"与"红线未接线"）
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=_COLUMNS).writeheader()

    # 首次运行可能没有到期样本，此时历史文件尚未创建。
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            all_rows = list(csv.DictReader(f))
    else:
        all_rows = []
    gate = redline_gate(all_rows, k_rolling, min_rows_arm)
    gate["n_new_rows"] = len(new_rows)
    if verbose:
        if gate["armed"]:
            print(f"[ic_redline] 门已武装：滚动{k_rolling}窗均值 "
                  f"{gate['rolling_k']:+.4f} vs 历史 P5 {gate['p5_ref']:+.4f}"
                  f"（参考 {gate['n_ref']} 行）"
                  f"{'——触发' if gate['fired'] else ''}", flush=True)
        else:
            print(f"[ic_redline] 引导期（有效行 {gate['n_ref']}/{min_rows_arm}），"
                  f"只记录不武装", flush=True)
    return gate
