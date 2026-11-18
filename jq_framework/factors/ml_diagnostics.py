"""ML 选股消费层诊断。

这些统计只描述模型分数被消费成组合时的暴露，不改变分数、排序或交易路径。
它们用于 P1 的同快照 A/B 登记，避免把 ``combine: twolevel`` 等线性配置误认为
已经作用于 ML 路径。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _mean_delta(values: pd.Series, selected: pd.Index) -> dict[str, float | int]:
    """返回全池均值、选中均值和选中相对全池的偏移。"""
    values = pd.to_numeric(values, errors="coerce").dropna()
    selected_values = values.reindex(selected).dropna()
    universe_mean = float(values.mean()) if not values.empty else float("nan")
    selected_mean = float(selected_values.mean()) if not selected_values.empty else float("nan")
    return {
        "universe_n": int(len(values)),
        "selected_n": int(len(selected_values)),
        "universe_mean": universe_mean,
        "selected_mean": selected_mean,
        "selected_minus_universe": selected_mean - universe_mean
        if np.isfinite(universe_mean) and np.isfinite(selected_mean) else float("nan"),
    }


def summarize_ml_exposure(score: pd.Series,
                          factor_scores: dict[str, pd.Series],
                          factors,
                          selected: list[str] | pd.Index,
                          previous: list[str] | pd.Index | None = None,
                          top_n: int | None = None,
                          buffer: int = 0) -> dict:
    """总结一次 ML 调仓的暴露和集中度。

    ``factor_scores`` 是模型输入的原始因子截面分数，``factors`` 是
    ``[(factor, weight), ...]``。ML 路径不使用 weight，因此族暴露按族内因子
    截面均值计算。所有统计只使用当前截面和已选股票，不读取未来数据。
    """
    score = pd.to_numeric(score, errors="coerce").dropna()
    selected = pd.Index(list(selected)).unique().intersection(score.index)
    previous_idx = (pd.Index(list(previous)).unique() if previous is not None
                    else pd.Index([], dtype=object))
    n_selected = len(selected)
    top_n_value = int(top_n if top_n is not None else n_selected)
    top_n_value = max(0, min(top_n_value, len(score)))
    top_symbols = pd.Index(score.sort_values(ascending=False).head(top_n_value).index)

    result = {
        "universe_n": int(len(score)),
        "selected_n": int(n_selected),
        "top_n": int(top_n_value),
        "buffer": int(buffer),
        "selected_score_mean": float(score.reindex(selected).mean()) if n_selected else float("nan"),
        "universe_score_mean": float(score.mean()) if not score.empty else float("nan"),
        "top_n_overlap": (float(len(selected.intersection(top_symbols)) / n_selected)
                          if n_selected else float("nan")),
        "previous_n": int(len(previous_idx)),
        "previous_retained": (float(len(selected.intersection(previous_idx)) / len(previous_idx))
                               if len(previous_idx) else float("nan")),
    }

    family_values: dict[str, list[pd.Series]] = {}
    for factor, _weight in factors:
        name = getattr(factor, "name", None)
        family = getattr(factor, "family", None) or name or "unknown"
        cs = factor_scores.get(name)
        if cs is not None and not cs.empty:
            family_values.setdefault(str(family), []).append(cs)

    family_exposure = {}
    for family, values in family_values.items():
        frame = pd.concat(values, axis=1).apply(pd.to_numeric, errors="coerce")
        family_cs = frame.mean(axis=1, skipna=True).dropna()
        family_exposure[family] = _mean_delta(family_cs, selected)
    result["family_exposure"] = family_exposure
    if "size" in family_exposure:
        result["size_exposure"] = family_exposure["size"]
    return result

