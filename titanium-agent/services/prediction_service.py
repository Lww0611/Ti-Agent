"""
性能预测服务（Phase4-Step2 / V2 Baseline Correction）。

V1（默认）：predict/ 根目录 BertXGBV2Model
V2（USE_V2_CORRECTION=1）：Baseline + Family Calibration + Residual Expert
"""

from __future__ import annotations

from typing import Any

from ml_paths import ensure_repo_root_on_path

ensure_repo_root_on_path()

from config import get_settings
from predict.bert_xgb_v2_model import BertXGBV2Model
from predict.builder import build_features

_DEFAULT_TRANSITION_TEMPERATURE = 882.0

_model: BertXGBV2Model | None = None


def get_predictor() -> BertXGBV2Model:
    """V1 进程内单例。"""
    global _model
    if _model is None:
        _model = BertXGBV2Model()
    return _model


def _to_builder_payload(
    composition: dict[str, float],
    process: str,
    transition_temperature: float | None,
) -> dict:
    temp = (
        float(transition_temperature)
        if transition_temperature is not None
        else _DEFAULT_TRANSITION_TEMPERATURE
    )
    process_text = (process or "").strip() or "as-received"
    return {
        "elements": composition or {},
        "heatTreatmentMode": "text",
        "heatTreatmentText": process_text,
        "transitionTemperature": temp,
    }


def predict_v1(
    composition: dict[str, float],
    process: str = "",
    transition_temperature: float | None = None,
) -> dict[str, float]:
    payload = _to_builder_payload(composition, process, transition_temperature)
    features = build_features(payload)
    result = get_predictor().predict(features)
    return {
        "strength": float(result["strength"]),
        "elongation": float(result["elongation"]),
    }


def predict_v2(
    composition: dict[str, float],
    process: str = "",
    transition_temperature: float | None = None,
) -> dict[str, Any]:
    from predict.correction_pipeline import correction_artifacts_ready, get_correction_pipeline

    if not correction_artifacts_ready():
        out = predict_v1(composition, process, transition_temperature)
        out["pipeline"] = {
            "name": "V1 fallback (correction artifacts missing)",
            "reasoning": ["Correction 权重未就绪，回退 V1 预测。"],
        }
        return out

    pipeline = get_correction_pipeline()
    result = pipeline.predict(composition, process)
    result["task"] = "prediction"
    return result


def predict(
    composition: dict[str, float],
    process: str = "",
    transition_temperature: float | None = None,
) -> dict[str, Any]:
    """
    预测抗拉强度与延伸率。

    USE_V2_CORRECTION=1 时使用 Baseline Correction Pipeline。
    """
    settings = get_settings()
    if settings.use_v2_correction:
        return predict_v2(composition, process, transition_temperature)
    return predict_v1(composition, process, transition_temperature)
