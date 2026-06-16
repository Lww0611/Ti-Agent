"""Shared correction evaluation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from predict.correction.calibration import apply_calibration
from predict.correction.residual import apply_residual_correction
from predict.correction_utils import (
    CORRECTION_DIR,
    batch_baseline_predict,
    build_features_for_df,
    compute_metrics,
    load_json,
    predict_xgb_booster,
)
from predict.material_family import FAMILY_TO_EXPERT_DIR

METHOD_PREFIXES = (
    "Baseline",
    "Calibration",
    "Residual",
    "Calibration_Residual",
    "Original_Expert",
)


def load_legacy_calibration() -> dict:
    path = CORRECTION_DIR / "family_calibration.json"
    return load_json(path) if path.is_file() else {}


def load_legacy_gate() -> dict:
    path = CORRECTION_DIR / "residual_gate_config.json"
    return load_json(path) if path.is_file() else {}


def load_router_config() -> dict:
    path = CORRECTION_DIR / "router_correction_config.json"
    return load_json(path) if path.is_file() else {}


def _legacy_cal_to_spec(cal_entry: dict) -> dict:
    if cal_entry.get("enabled"):
        return {"type": "linear_ridge", "a": cal_entry["a"], "b": cal_entry["b"]}
    return {"type": "none"}


def _load_residual_booster(expert_subdir: str, target: str) -> xgb.Booster | None:
    fname = "rm_residual_xgb.json" if target == "Rm" else "a_residual_xgb.json"
    path = CORRECTION_DIR / expert_subdir / fname
    if not path.is_file():
        return None
    booster = xgb.Booster()
    booster.load_model(str(path))
    return booster


def _legacy_residual_cfg(
    gate_family: dict,
    target: str,
    router_entry: dict | None = None,
) -> dict:
    if router_entry and "residual" in router_entry:
        return router_entry["residual"]
    enabled = bool(gate_family.get(target, {}).get("enabled", False))
    return {
        "enabled": enabled,
        "gamma": 1.0,
        "residual_mean": 0.0,
        "residual_std": 1.0,
        "clip_low": -np.inf,
        "clip_high": np.inf,
    }


def evaluate_family_split(
    family: str,
    split_df: pd.DataFrame,
    split_name: str,
    baseline,
    expert,
    encoder,
    expert_subdir: str,
    cal_family: dict | None = None,
    gate_family: dict | None = None,
    router_family: dict | None = None,
    *,
    ablation_mode: bool = True,
) -> list[dict]:
    """Evaluate all correction methods on one family split."""
    if len(split_df) == 0:
        return []

    cal_family = cal_family or {}
    gate_family = gate_family or {}
    router_family = router_family or {}

    X = build_features_for_df(split_df, encoder)
    y_rm = split_df["Rm"].to_numpy(dtype=np.float32)
    y_a = split_df["A"].to_numpy(dtype=np.float32)

    bl_rm, bl_a = batch_baseline_predict(baseline, split_df)
    if expert:
        ex_rm, ex_a = batch_baseline_predict(expert, split_df)
    else:
        ex_rm, ex_a = bl_rm.copy(), bl_a.copy()

    rm_booster = _load_residual_booster(expert_subdir, "Rm")
    a_booster = _load_residual_booster(expert_subdir, "A")

    def _target_row(
        target: str,
        booster,
    ) -> tuple[dict, dict, dict, dict]:
        router_entry = router_family.get(target, {})
        if router_entry:
            cal_spec = router_entry.get("calibration", {"type": "none"})
            res_spec = _legacy_residual_cfg(gate_family, target, router_entry)
        else:
            cal_spec = _legacy_cal_to_spec(cal_family.get(target, {}))
            res_spec = _legacy_residual_cfg(gate_family, target)

        has_booster = booster is not None
        if ablation_mode:
            cal_on = cal_spec
            res_on = {
                **res_spec,
                "enabled": has_booster,
                "gamma": 1.0,
            }
        else:
            enabled = router_entry.get("enabled", False) if router_entry else False
            cal_on = cal_spec if enabled and cal_spec.get("type") != "none" else {"type": "none"}
            res_on = res_spec if enabled else {**res_spec, "enabled": False}

        return cal_spec, res_spec, cal_on, res_on

    cal_rm_spec, _, cal_rm_on, res_rm_on = _target_row("Rm", rm_booster)
    cal_a_spec, _, cal_a_on, res_a_on = _target_row("A", a_booster)

    cal_rm = apply_calibration(bl_rm, cal_rm_on)
    cal_a = apply_calibration(bl_a, cal_a_on)

    res_rm = apply_residual_correction(bl_rm, rm_booster, X, res_rm_on)
    res_a = apply_residual_correction(bl_a, a_booster, X, res_a_on)

    full_rm = apply_residual_correction(cal_rm, rm_booster, X, res_rm_on)
    full_a = apply_residual_correction(cal_a, a_booster, X, res_a_on)

    methods = {
        "Baseline": (bl_rm, bl_a),
        "Calibration": (cal_rm, cal_a),
        "Residual": (res_rm, res_a),
        "Calibration_Residual": (full_rm, full_a),
        "Original_Expert": (ex_rm, ex_a),
    }

    rows: list[dict] = []
    for target, y_true, preds in [
        ("Rm", y_rm, {k: v[0] for k, v in methods.items()}),
        ("A", y_a, {k: v[1] for k, v in methods.items()}),
    ]:
        metrics = {name: compute_metrics(y_true, pred) for name, pred in preds.items()}
        row: dict = {
            "Family": family,
            "Target": target,
            "Split": split_name,
            "n_samples": len(split_df),
        }
        for prefix in METHOD_PREFIXES:
            row[f"{prefix}_R2"] = metrics[prefix]["r2"]
            row[f"{prefix}_MAE"] = metrics[prefix]["mae"]
            row[f"{prefix}_RMSE"] = metrics[prefix]["rmse"]
        rows.append(row)
    return rows


def annotate_best_method(rows: list[dict]) -> list[dict]:
    for row in rows:
        best = min(METHOD_PREFIXES, key=lambda m: row[f"{m}_MAE"])
        row["Best_Method_By_Val"] = best
    return rows


def best_method_by_val(val_rows: list[dict], test_rows: list[dict]) -> list[dict]:
    """Attach Best_Method_By_Val and Best_Method_Test_MAE to test rows."""
    val_lookup = {(r["Family"], r["Target"]): r for r in val_rows}
    out = []
    for tr in test_rows:
        key = (tr["Family"], tr["Target"])
        vr = val_lookup.get(key)
        if vr is None:
            tr["Best_Method_By_Val"] = "Baseline"
            tr["Best_Method_Test_MAE"] = tr["Baseline_MAE"]
            out.append(tr)
            continue
        best = min(METHOD_PREFIXES, key=lambda m: vr[f"{m}_MAE"])
        tr["Best_Method_By_Val"] = best
        tr["Best_Method_Test_MAE"] = tr[f"{best}_MAE"]
        out.append(tr)
    return out
