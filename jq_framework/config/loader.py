"""按优先级选择一份完整配置。

先检查显式路径和 JQ_CONFIG，再按市场查找候选文件。未指定市场时，
依次尝试期货、股票和通用配置。最后尝试 configs/example.yaml。
相对路径基于仓库根目录，详见 docs/configuration.md。
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import yaml

# 仓库根 = 本文件的上三级（jq_framework/config/loader.py → 仓库根）
# 注意：拆分为 jq_framework/ 包后此处自动跟随，无需改硬编码层级。
REPO_ROOT = Path(__file__).resolve().parents[2]

_PRIVATE_DIR = "private/configs"
_PUBLIC_DIR = "configs"
_LEGACY_NAME = "config.yaml"
_EXAMPLE_NAME = "example.yaml"


def _candidates(market: str | None = None) -> list[Path]:
    names = [f"{market}.yaml"] if market else ["futures.yaml", "stock.yaml", _LEGACY_NAME]
    out: list[Path] = []
    for base in (_PRIVATE_DIR, _PUBLIC_DIR):
        out.extend(REPO_ROOT / base / n for n in names)
    if not market:
        out.append(REPO_ROOT / _LEGACY_NAME)               # 旧位置兜底
        out.append(REPO_ROOT / _PUBLIC_DIR / _EXAMPLE_NAME)  # 外部用户最后兜底
    else:
        # 指定 market 时也给示例兜底，保证外部用户开箱能跑
        out.append(REPO_ROOT / _PUBLIC_DIR / _EXAMPLE_NAME)
    return out


def find_config(path: str | Path | None = None, market: str | None = None) -> Path:
    """按发现链定位配置文件；找不到则 fail-loud 并列出所有尝试过的路径。"""
    if path:
        p = Path(path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if not p.exists():
            raise FileNotFoundError(f"配置文件不存在: {p}")
        return p

    env = os.environ.get("JQ_CONFIG")
    if env:
        p = Path(env)
        if not p.is_absolute():
            p = REPO_ROOT / p
        if p.exists():
            return p

    tried = _candidates(market)
    for p in tried:
        if p.exists():
            return p

    listing = "\n".join(f"  - {p}" for p in tried)
    raise FileNotFoundError(
        f"找不到配置文件（market={market!r}）。已尝试:\n{listing}\n"
        f"提示: 外部用户请从 configs/example.yaml 复制一份并改名；"
        f"作者请确认私有 submodule 已初始化（git submodule update --init）。")


def load_config(path: str | Path | None = None, market: str | None = None) -> dict:
    """加载配置字典。path 为 None 时走发现链。"""
    p = find_config(path, market)
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}

@contextmanager
def use_config(path):
    """让 CLI 的嵌套数据读取使用同一份显式配置。"""
    if path is None:
        yield
        return
    previous = os.environ.get("JQ_CONFIG")
    os.environ["JQ_CONFIG"] = str(find_config(path))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("JQ_CONFIG", None)
        else:
            os.environ["JQ_CONFIG"] = previous
