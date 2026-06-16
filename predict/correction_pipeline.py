"""
Baseline Correction 推理 Pipeline。

Baseline → Family Calibration → Residual Expert → Final
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from predict.bert_xgb_v2_model import BertXGBV2Model
from predict.correction.calibration import apply_calibration
from predict.correction.residual import apply_residual_correction
from predict.correction_utils import (
    BASELINE_DIR,
    CORRECTION_DIR,
    ROUTER_CONFIG_NAME,
    composition_to_v2_features,
    predict_xgb_booster,
)
from predict.material_family import (
    FAMILY_TO_EXPERT_DIR,
    classify_family_from_composition,
    compute_moeq_from_composition,
    normalize_composition,
)

_pipeline: "CorrectionPipeline | None" = None


class CorrectionPipeline:
    def __init__(self, correction_dir: Path | None = None) -> None:
        self.correction_dir = (correction_dir or CORRECTION_DIR).resolve()
        self.baseline = BertXGBV2Model(weights_dir=BASELINE_DIR)
        self.router = self._load_json(ROUTER_CONFIG_NAME, {})
        self.calibration = self._load_json("family_calibration.json", {})
        self.gate = self._load_json("residual_gate_config.json", {})
        self._residual_cache: dict[str, dict[str, xgb.Booster | None]] = {}

    def _load_json(self, name: str, default: dict) -> dict:
        path = self.correction_dir / name
        if not path.is_file():
            return default
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _uses_router(self) -> bool:
        return bool(self.router)

    def _get_target_config(self, family: str, target: str) -> dict:
        if self._uses_router():
            return self.router.get(family, {}).get(target, {})
        cal = self.calibration.get(family, {}).get(target, {})
        gate = self.gate.get(family, {}).get(target, {})
        cal_spec = {"type": "none"}
        if cal.get("enabled"):
            cal_spec = {"type": "linear_ridge", "a": cal["a"], "b": cal["b"]}
        return {
            "method": "legacy",
            "enabled": cal.get("enabled") or gate.get("enabled"),
            "calibration": cal_spec,
            "residual": {
                "enabled": gate.get("enabled", False),
                "gamma": 1.0,
                "residual_mean": 0.0,
                "residual_std": 1.0,
                "clip_low": -1e9,
                "clip_high": 1e9,
            },
            "val": {},
        }

    def _get_residual_booster(self, family: str, target: str) -> xgb.Booster | None:
        if family not in self._residual_cache:
            self._residual_cache[family] = {"Rm": None, "A": None}
        if self._residual_cache[family][target] is not None:
            return self._residual_cache[family][target]
        sub = FAMILY_TO_EXPERT_DIR.get(family)
        if not sub:
            return None
        fname = "rm_residual_xgb.json" if target == "Rm" else "a_residual_xgb.json"
        path = self.correction_dir / sub / fname
        if not path.is_file():
            self._residual_cache[family][target] = None
            return None
        b = xgb.Booster()
        b.load_model(str(path))
        self._residual_cache[family][target] = b
        return b

    def classify_family(self, composition: dict[str, float]) -> tuple[str, float]:
        comp = normalize_composition(composition)
        moeq = compute_moeq_from_composition(comp)
        family = classify_family_from_composition(comp, moeq)
        return family, moeq

    def _describe_calibration(self, family: str, target: str, cal: dict) -> str:
        cal_type = cal.get("type", "none")
        if cal_type == "none":
            return f"{family}-{target} calibration disabled (none)."
        if cal_type == "bias_only":
            return f"{family}-{target} bias calibration enabled (b={cal.get('bias', 0):.2f})."
        if cal_type == "linear_ridge":
            return (
                f"{family}-{target} ridge calibration enabled "
                f"(a={cal.get('a', 1):.3f}, b={cal.get('b', 0):.2f})."
            )
        return f"{family}-{target} calibration disabled."

    def _describe_residual(self, family: str, target: str, res: dict, enabled: bool) -> str:
        if not enabled or not res.get("enabled"):
            val = self._get_target_config(family, target).get("val", {})
            rel = val.get("relative_improvement")
            if rel is not None:
                return (
                    f"{family}-{target} residual correction disabled "
                    f"(validation improvement did not reach threshold)."
                )
            return f"{family}-{target} residual correction disabled."
        gamma = res.get("gamma", 1.0)
        return f"{family}-{target} residual shrinkage enabled (γ={gamma:.2f})."

    def predict_with_correction(
        self,
        composition: dict[str, float],
        process: str = "",
    ) -> dict[str, Any]:
        comp = normalize_composition(composition)
        family, moeq = self.classify_family(comp)
        features = composition_to_v2_features(comp, process)

        base_result = self.baseline.predict(features)
        y_rm = float(base_result["strength"])
        y_a = float(base_result["elongation"])
        baseline_rm, baseline_a = y_rm, y_a

        cfg_rm = self._get_target_config(family, "Rm")
        cfg_a = self._get_target_config(family, "A")

        reasoning: list[str] = [
            f"Material Analysis: Alloy family={family}, Moeq={moeq:.2f}",
            "Model Routing: Global baseline model selected as primary predictor.",
        ]

        correction_applied = False

        for target, cfg in [("Rm", cfg_rm), ("A", cfg_a)]:
            enabled = cfg.get("enabled", False)
            cal = cfg.get("calibration", {"type": "none"})
            res = cfg.get("residual", {"enabled": False})

            if not enabled:
                reason = cfg.get("reason", "")
                stab = cfg.get("stability", {})
                if reason == "multiseed_stability_failed":
                    reasoning.append(
                        f"Family correction checked for {family}-{target}: disabled "
                        f"(multi-seed win_rate={stab.get('win_rate', 0):.0%} "
                        f"below stability threshold)."
                    )
                else:
                    reasoning.append(
                        f"Family correction checked for {family}-{target}: disabled "
                        f"(method={cfg.get('method', 'baseline')})."
                    )
                continue

            correction_applied = True
            y = baseline_rm if target == "Rm" else baseline_a
            y = float(apply_calibration(np.array([y]), cal)[0])
            reasoning.append(self._describe_calibration(family, target, cal))

            if res.get("enabled"):
                booster = self._get_residual_booster(family, target)
                X = self.baseline._feature_matrix(features)
                y_arr = np.array([y], dtype=np.float32)
                y = float(
                    apply_residual_correction(y_arr, booster, X, res)[0]
                )
                reasoning.append(self._describe_residual(family, target, res, True))
            else:
                reasoning.append(self._describe_residual(family, target, res, False))

            if target == "Rm":
                y_rm = y
            else:
                y_a = max(0.0, y)

        if not correction_applied:
            reasoning.append(
                "No family-specific correction applied; baseline predictions used."
            )

        method_rm = cfg_rm.get("method", "baseline")
        method_a = cfg_a.get("method", "baseline")
        pipeline_name = method_rm if method_rm == method_a else f"{method_rm}+{method_a}"

        return {
            "prediction": {"strength": round(y_rm, 2), "elongation": round(y_a, 2)},
            "strength": round(y_rm, 2),
            "elongation": round(y_a, 2),
            "family": family,
            "moeq": moeq,
            "pipeline": pipeline_name,
            "correction_applied": correction_applied,
            "baseline_prediction": {
                "strength": round(baseline_rm, 2),
                "elongation": round(baseline_a, 2),
            },
            "reasoning": reasoning,
        }

    def predict(
        self,
        composition: dict[str, float],
        process: str = "",
    ) -> dict[str, Any]:
        result = self.predict_with_correction(composition, process)
        cfg_rm = self._get_target_config(result["family"], "Rm")
        cfg_a = self._get_target_config(result["family"], "A")
        return {
            "strength": result["strength"],
            "elongation": result["elongation"],
            "family": result["family"],
            "moeq": result["moeq"],
            "pipeline": {
                "name": result["pipeline"],
                "baseline_strength": result["baseline_prediction"]["strength"],
                "baseline_elongation": result["baseline_prediction"]["elongation"],
                "correction_applied": result["correction_applied"],
                "calibration_rm_enabled": cfg_rm.get("enabled", False),
                "calibration_a_enabled": cfg_a.get("enabled", False),
                "residual_rm_enabled": cfg_rm.get("residual", {}).get("enabled", False),
                "residual_a_enabled": cfg_a.get("residual", {}).get("enabled", False),
                "reasoning": result["reasoning"],
            },
        }


def get_correction_pipeline() -> CorrectionPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = CorrectionPipeline()
    return _pipeline


def correction_artifacts_ready() -> bool:
    d = CORRECTION_DIR
    has_router = (d / ROUTER_CONFIG_NAME).is_file()
    has_legacy = (
        (d / "family_calibration.json").is_file()
        and (d / "residual_gate_config.json").is_file()
    )
    return (has_router or has_legacy) and (BASELINE_DIR / "manifest.json").is_file()
