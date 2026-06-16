"""Core training logic for Baseline Correction router."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from predict.correction.calibration import apply_calibration, fit_calibration
from predict.correction.residual import (
    apply_residual_correction,
    clip_bounds,
    residual_stats,
    scale_residual,
)
from predict.correction_gating import (
    MIN_TRAIN_FOR_RESIDUAL,
    allowed_calibration_types,
    should_enable_correction,
)
from predict.correction_utils import (
    CORRECTION_DIR,
    EXPERT_FAMILIES,
    RESIDUAL_A_PARAMS,
    RESIDUAL_GAMMAS,
    RESIDUAL_RM_PARAMS,
    batch_baseline_predict,
    build_features_for_df,
    get_family_splits,
    train_xgb_residual,
)
from predict.material_family import FAMILY_TO_EXPERT_DIR

TARGETS = [
    ("Rm", "Rm", RESIDUAL_RM_PARAMS, "rm_residual_xgb.json"),
    ("A", "A", RESIDUAL_A_PARAMS, "a_residual_xgb.json"),
]


def method_label(cal_type: str, gamma: float, has_residual: bool) -> str:
    if cal_type == "none" and (not has_residual or gamma <= 0):
        return "baseline"
    if cal_type == "none":
        return "residual"
    if not has_residual or gamma <= 0:
        return cal_type
    return f"{cal_type}_residual"


def search_best_pipeline(
    family: str,
    target_key: str,
    y_train: np.ndarray,
    y_val: np.ndarray,
    base_train: np.ndarray,
    base_val: np.ndarray,
    booster: xgb.Booster | None,
    X_val: np.ndarray | None,
    residual_meta: dict | None,
    n_val: int,
) -> tuple[str, dict, float, float, float]:
    allowed = allowed_calibration_types(n_val)
    baseline_val_mae = float(np.mean(np.abs(y_val - base_val)))
    best_method = "baseline"
    best_mae = baseline_val_mae
    best_entry: dict = {
        "method": "baseline",
        "calibration": {"type": "none"},
        "residual": {"enabled": False},
        "val": {
            "baseline_mae": round(baseline_val_mae, 4),
            "method_mae": round(baseline_val_mae, 4),
            "absolute_improvement": 0.0,
            "relative_improvement": 0.0,
        },
        "enabled": False,
    }

    has_residual = booster is not None and residual_meta is not None

    for cal_type in allowed:
        cal_spec = {"type": "none"} if cal_type == "none" else fit_calibration(
            cal_type, y_train, base_train
        )

        for gamma in RESIDUAL_GAMMAS:
            if not has_residual and gamma > 0:
                continue

            y_corr = apply_calibration(base_val, cal_spec)
            res_cfg = {
                "enabled": has_residual and gamma > 0,
                "gamma": gamma,
                **(residual_meta or {}),
            }
            if res_cfg["enabled"] and booster is not None and X_val is not None:
                y_corr = apply_residual_correction(y_corr, booster, X_val, res_cfg)

            val_mae = float(np.mean(np.abs(y_val - y_corr)))
            enabled, abs_imp, rel_imp = should_enable_correction(
                baseline_val_mae, val_mae, target_key
            )
            method = method_label(cal_type, gamma, has_residual)

            if method != "baseline" and enabled and val_mae < best_mae:
                best_mae = val_mae
                best_method = method
                best_entry = {
                    "method": method,
                    "calibration": cal_spec,
                    "residual": {
                        "enabled": res_cfg["enabled"],
                        "model_path": (
                            f"{FAMILY_TO_EXPERT_DIR[family]}/"
                            f"{'rm' if target_key == 'Rm' else 'a'}_residual_xgb.json"
                        ),
                        "gamma": gamma,
                        "residual_mean": res_cfg.get("residual_mean", 0.0),
                        "residual_std": res_cfg.get("residual_std", 1.0),
                        "clip_low": res_cfg.get("clip_low", 0.0),
                        "clip_high": res_cfg.get("clip_high", 0.0),
                    },
                    "val": {
                        "baseline_mae": round(baseline_val_mae, 4),
                        "method_mae": round(val_mae, 4),
                        "absolute_improvement": round(abs_imp, 4),
                        "relative_improvement": round(rel_imp, 4),
                    },
                    "enabled": True,
                }

    if best_method == "baseline":
        best_entry["enabled"] = False
        best_entry["val"]["method_mae"] = round(best_mae, 4)

    return best_method, best_entry, baseline_val_mae, best_mae, best_entry["val"]["relative_improvement"]


def build_router_config(
    df: pd.DataFrame,
    baseline,
    *,
    correction_dir: Path | None = None,
    save_models: bool = True,
    verbose: bool = True,
) -> dict:
    """Train correction artifacts and return router config."""
    correction_dir = (correction_dir or CORRECTION_DIR).resolve()
    encoder = baseline.encoder
    router: dict = {}

    for family in EXPERT_FAMILIES:
        router[family] = {}
        splits = get_family_splits(df, family)
        train_df, val_df = splits["train"], splits["val"]
        expert_dir = correction_dir / FAMILY_TO_EXPERT_DIR[family]
        if save_models:
            expert_dir.mkdir(parents=True, exist_ok=True)

        if len(train_df) == 0:
            continue

        X_train = build_features_for_df(train_df, encoder)
        X_val = build_features_for_df(val_df, encoder) if len(val_df) else None
        tr_rm, tr_a = batch_baseline_predict(baseline, train_df)
        va_rm, va_a = (
            batch_baseline_predict(baseline, val_df) if len(val_df) else (None, None)
        )

        for target_key, col, params, fname in TARGETS:
            y_tr = train_df[col].to_numpy(dtype=np.float32)
            base_tr = tr_rm if target_key == "Rm" else tr_a
            booster = None
            residual_meta = None

            if len(train_df) >= MIN_TRAIN_FOR_RESIDUAL:
                residual_tr = y_tr - base_tr
                stats = residual_stats(residual_tr)
                bounds = clip_bounds(residual_tr)
                scaled_tr = scale_residual(
                    residual_tr, stats["residual_mean"], stats["residual_std"]
                )
                booster = train_xgb_residual(X_train, scaled_tr, params)
                if save_models:
                    booster.save_model(str(expert_dir / fname))
                residual_meta = {**stats, **bounds}

            if len(val_df) == 0 or va_rm is None:
                router[family][target_key] = {
                    "method": "baseline",
                    "calibration": {"type": "none"},
                    "residual": {"enabled": False},
                    "val": {"baseline_mae": None, "method_mae": None},
                    "enabled": False,
                    "reason": "no_val_set",
                }
                continue

            y_va = val_df[col].to_numpy(dtype=np.float32)
            base_va = va_rm if target_key == "Rm" else va_a
            method, entry, base_mae, best_mae, rel_imp = search_best_pipeline(
                family,
                target_key,
                y_tr,
                y_va,
                base_tr,
                base_va,
                booster,
                X_val,
                residual_meta,
                len(val_df),
            )
            if not entry["residual"].get("enabled"):
                entry["residual"] = {"enabled": False}
            router[family][target_key] = entry
            if verbose:
                print(
                    f"  {family} {target_key}: method={method} enabled={entry['enabled']} "
                    f"val_mae {base_mae:.2f} → {best_mae:.2f} (rel={rel_imp:.3f})"
                )

    return router


def apply_router_to_arrays(
    y_base: np.ndarray,
    y_true: np.ndarray,
    cfg: dict,
    booster: xgb.Booster | None,
    X: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Apply router config; return predictions and baseline/corrected MAE."""
    if not cfg.get("enabled"):
        mae = float(np.mean(np.abs(y_true - y_base)))
        return y_base.copy(), mae, mae

    cal = cfg.get("calibration", {"type": "none"})
    res = cfg.get("residual", {"enabled": False})
    y = apply_calibration(y_base, cal)
    if res.get("enabled") and booster is not None:
        y = apply_residual_correction(y, booster, X, res)
    mae_base = float(np.mean(np.abs(y_true - y_base)))
    mae_corr = float(np.mean(np.abs(y_true - y)))
    return y, mae_base, mae_corr
