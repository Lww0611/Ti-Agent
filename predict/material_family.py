"""钛合金 Moeq / Family 分类规则（与 Phase 1 数据集整合一致）。"""

from __future__ import annotations

from typing import Mapping

V2_ELEMENTS = [
    "Ti", "Al", "V", "Mo", "Nb", "Ta", "Cr", "Fe", "Mn", "Ni", "Co",
    "W", "Zr", "Sn", "Si", "Cu", "O", "N", "C",
]

EXPERT_FAMILIES = ["Alpha", "AlphaBeta", "NearBeta", "HighOxygen"]

FAMILY_TO_EXPERT_DIR = {
    "Alpha": "alpha",
    "AlphaBeta": "alphabeta",
    "NearBeta": "nearbeta",
    "HighOxygen": "highoxygen",
}


def compute_moeq_from_composition(comp: Mapping[str, float]) -> float:
    """从成分 dict 计算 Mo equivalent（wt.%）。"""
    def _g(k: str) -> float:
        return float(comp.get(k, 0.0) or 0.0)

    moeq = (
        _g("Mo")
        + 0.67 * _g("V")
        + 0.44 * _g("W")
        + 0.28 * _g("Nb")
        + 0.22 * _g("Ta")
        + 1.6 * _g("Cr")
        + 1.25 * _g("Ni")
        + 1.7 * _g("Mn")
        + 1.7 * _g("Co")
        + 2.5 * _g("Fe")
    )
    return round(float(moeq), 2)


def classify_family_from_composition(comp: Mapping[str, float], moeq: float | None = None) -> str:
    """根据成分（及可选 Moeq）划分 Family。Beta 合并入 NearBeta。"""
    ti, al, v, mo = (
        float(comp.get("Ti", 0.0) or 0.0),
        float(comp.get("Al", 0.0) or 0.0),
        float(comp.get("V", 0.0) or 0.0),
        float(comp.get("Mo", 0.0) or 0.0),
    )
    if ti > 95 and al < 1 and v < 1 and mo < 1:
        return "HighOxygen"
    m = moeq if moeq is not None else compute_moeq_from_composition(comp)
    if m < 2:
        return "Alpha"
    if m < 10:
        return "AlphaBeta"
    # Moeq >= 10 → NearBeta（含原 Beta）
    return "NearBeta"


def normalize_composition(comp: Mapping[str, float]) -> dict[str, float]:
    """补齐 19 元素，Ti 平衡。"""
    out = {el: float(comp.get(el, 0.0) or 0.0) for el in V2_ELEMENTS}
    if out["Ti"] <= 0:
        others = sum(out[el] for el in V2_ELEMENTS if el != "Ti")
        out["Ti"] = max(0.0, 100.0 - others)
    return out
