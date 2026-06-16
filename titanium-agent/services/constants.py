"""
模型与 Design 相关常量（对齐 docs/07、docs/10）。

agent/tools 与 api 层仅引用本模块，不重复定义顺序。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from config import get_settings

# --- Prediction：23 维数值特征顺序（22 元素 + 相变温度）---
FEATURE_ORDER: list[str] = [
    "Ti", "Mo", "Al", "Sn", "V", "Zr", "Cr", "Nb", "Ta", "Fe",
    "W", "Si", "O", "C", "N", "H", "Ni", "Cu", "B", "Mn", "Y", "Zn",
    "transition_temperature",
]

# --- CVAE：14 元素（与 cvae_composition.pt meta["elements"] 一致）---
CVAE_ELEMENTS: list[str] = [
    "Ti", "Al", "Sn", "V", "Zr", "Mo", "Cr", "Nb", "Ta", "Fe", "Si", "O", "C", "N",
]

# 文档 07 别名
CVAE_ELEMENT_ORDER = CVAE_ELEMENTS

# --- 平台补零：CVAE 不生成，对接 Prediction / 全表时补 0.0 ---
PLATFORM_EXTRA_ELEMENTS: list[str] = [
    "W", "H", "Ni", "Cu", "B", "Mn", "Y", "Zn",
]

PLATFORM_PAD_ZERO_ELEMENTS = PLATFORM_EXTRA_ELEMENTS

# Design 验证调用 Prediction 时，未传相变温度与 prediction_service 一致
DESIGN_VERIFY_TRANSITION_TEMPERATURE = 882.0


def load_cvae_constraints(path: Path | None = None) -> dict[str, list[float]]:
    """从 JSON 加载 CVAE 元素含量上下界；键须覆盖 CVAE_ELEMENTS。"""
    p = path or get_settings().cvae_constraints_path
    if not p.is_file():
        raise FileNotFoundError(f"CVAE constraints 不存在: {p}")

    with open(p, encoding="utf-8") as f:
        raw = json.load(f)

    constraints: dict[str, list[float]] = {}
    for ele in CVAE_ELEMENTS:
        if ele not in raw:
            raise ValueError(f"constraints 缺少元素: {ele}")
        bounds = raw[ele]
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            raise ValueError(f"constraints[{ele}] 须为 [min, max]")
        constraints[ele] = [float(bounds[0]), float(bounds[1])]

    return constraints


def expand_composition_to_platform(cvae_composition: dict[str, float]) -> dict[str, float]:
    """
    14 元素 CVAE 输出 → 22 元素平台字典（8 元素补 0.0）。
    已存在于 cvae_composition 的键保留原值。
    """
    out = {ele: 0.0 for ele in PLATFORM_EXTRA_ELEMENTS}
    for ele in CVAE_ELEMENTS:
        out[ele] = float(cvae_composition.get(ele, 0.0))
    for ele, val in cvae_composition.items():
        if ele not in CVAE_ELEMENTS and ele not in PLATFORM_EXTRA_ELEMENTS:
            out[ele] = float(val)
    return out


def full_element_keys() -> list[str]:
    """22 元素符号列表（不含 transition_temperature）。"""
    return [e for e in FEATURE_ORDER if e != "transition_temperature"]
