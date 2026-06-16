"""
逆向设计服务（Phase4-Step4）。

流程：CVAE 采样 5 组 → 22 元素补零 → prediction_service 验证 → total_error 排序
"""

from __future__ import annotations

from ml_paths import ensure_repo_root_on_path

ensure_repo_root_on_path()

from config import get_settings
from services import prediction_service
from services.constants import (
    DESIGN_VERIFY_TRANSITION_TEMPERATURE,
    expand_composition_to_platform,
    load_cvae_constraints,
)

DESIGN_SAMPLE_COUNT = 5

_generator = None


def get_generator():
    """进程内 CVAE 单例（延迟 import torch，避免与 ST 加载顺序冲突）。"""
    global _generator
    if _generator is None:
        from inverse.cvae_generator import CompositionGenerator

        settings = get_settings()
        _generator = CompositionGenerator(
            ckpt_path=str(settings.cvae_ckpt),
            scaler_path=str(settings.cvae_scaler),
            device="cpu",
        )
    return _generator


def _rank_candidates(
    raw_samples: list[dict[str, float]],
    target_strength: float,
    target_elongation: float,
    verify_process: str,
) -> list[dict]:
    """对 CVAE 样本预测、算误差并排序。"""
    scored: list[dict] = []
    for comp_14 in raw_samples:
        composition = expand_composition_to_platform(comp_14)
        pred = prediction_service.predict(
            composition=composition,
            process=verify_process,
            transition_temperature=DESIGN_VERIFY_TRANSITION_TEMPERATURE,
        )
        pred_strength = pred["strength"]
        pred_elongation = pred["elongation"]
        strength_error = abs(pred_strength - target_strength)
        elongation_error = abs(pred_elongation - target_elongation)
        total_error = strength_error + elongation_error
        scored.append(
            {
                "composition": composition,
                "predicted_strength": pred_strength,
                "predicted_elongation": pred_elongation,
                "strength_error": round(strength_error, 4),
                "elongation_error": round(elongation_error, 4),
                "total_error": round(total_error, 4),
            }
        )

    scored.sort(key=lambda x: x["total_error"])
    for i, item in enumerate(scored, start=1):
        item["rank"] = i
    return scored


def design(
    target_strength: float,
    target_elongation: float,
    *,
    n_samples: int = DESIGN_SAMPLE_COUNT,
) -> dict:
    """
    逆向设计：生成候选并排序。

    Returns:
        {"candidates": [...], "recommended_candidate": {...}}
    """
    settings = get_settings()
    constraints = load_cvae_constraints()
    # 先预热 Prediction，避免 CVAE(torch) 之后再加载 ST 时在部分环境 segfault
    prediction_service.get_predictor()
    generator = get_generator()

    # 单点目标 → [v, v]，使条件网格退化为单中心
    strength_range = [float(target_strength), float(target_strength)]
    elongation_range = [float(target_elongation), float(target_elongation)]

    raw = generator.sample_compositions(
        constraints=constraints,
        target_strength=strength_range,
        target_elongation=elongation_range,
        n_samples=n_samples,
    )

    candidates = _rank_candidates(
        raw,
        target_strength=float(target_strength),
        target_elongation=float(target_elongation),
        verify_process=settings.design_verify_process,
    )

    recommended = candidates[0] if candidates else None
    return {
        "candidates": candidates,
        "recommended_candidate": recommended,
    }
