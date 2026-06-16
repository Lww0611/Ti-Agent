"""Validation-based gating for Baseline Correction."""

from __future__ import annotations

MIN_REL_IMPROVEMENT_RM = 0.01
MIN_ABS_IMPROVEMENT_RM = 2.0
MIN_REL_IMPROVEMENT_A = 0.01
MIN_ABS_IMPROVEMENT_A = 0.1

MIN_VAL_FOR_CALIBRATION = 5
MIN_VAL_FOR_LINEAR_RIDGE = 8
MIN_TRAIN_FOR_RESIDUAL = 80

MULTISEED_WIN_RATE_THRESHOLD = 0.6


def thresholds_for_target(target: str) -> tuple[float, float]:
    if target == "Rm":
        return MIN_REL_IMPROVEMENT_RM, MIN_ABS_IMPROVEMENT_RM
    return MIN_REL_IMPROVEMENT_A, MIN_ABS_IMPROVEMENT_A


def compute_improvement(baseline_mae: float, corrected_mae: float) -> tuple[float, float]:
    abs_imp = baseline_mae - corrected_mae
    rel_imp = abs_imp / baseline_mae if baseline_mae > 0 else 0.0
    return abs_imp, rel_imp


def should_enable_correction(
    baseline_mae: float,
    corrected_mae: float,
    target: str,
) -> tuple[bool, float, float]:
    abs_imp, rel_imp = compute_improvement(baseline_mae, corrected_mae)
    min_rel, min_abs = thresholds_for_target(target)
    enabled = abs_imp >= min_abs and rel_imp >= min_rel
    return enabled, abs_imp, rel_imp


def allowed_calibration_types(n_val: int) -> list[str]:
    if n_val < MIN_VAL_FOR_CALIBRATION:
        return ["none"]
    if n_val < MIN_VAL_FOR_LINEAR_RIDGE:
        return ["none", "bias_only"]
    return ["none", "bias_only", "linear_ridge"]
