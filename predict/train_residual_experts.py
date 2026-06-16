#!/usr/bin/env python3
"""训练 Residual Expert（Baseline 残差修正）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from predict.correction_utils import (  # noqa: E402
    CORRECTION_DIR,
    EXPERT_FAMILIES,
    MIN_TRAIN_FOR_RESIDUAL,
    RESIDUAL_A_PARAMS,
    RESIDUAL_RM_PARAMS,
    RESULTS_DIR,
    batch_baseline_predict,
    build_features_for_df,
    compute_metrics,
    get_family_splits,
    load_baseline_model,
    load_master_with_split,
    predict_xgb_booster,
    save_json,
    train_xgb_residual,
)
from predict.material_family import FAMILY_TO_EXPERT_DIR

TARGETS = [
    ("Rm", "Rm", RESIDUAL_RM_PARAMS, "rm_residual_xgb.json"),
    ("A", "A", RESIDUAL_A_PARAMS, "a_residual_xgb.json"),
]


def main() -> int:
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")

    df = load_master_with_split()
    baseline = load_baseline_model()
    encoder = baseline.encoder
    gate_config: dict = {}
    eval_rows: list[dict] = []

    for family in EXPERT_FAMILIES:
        gate_config[family] = {}
        splits = get_family_splits(df, family)
        train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
        expert_dir = CORRECTION_DIR / FAMILY_TO_EXPERT_DIR[family]
        expert_dir.mkdir(parents=True, exist_ok=True)

        if len(train_df) < MIN_TRAIN_FOR_RESIDUAL:
            for target_key, _, _, _ in TARGETS:
                gate_config[family][target_key] = {
                    "enabled": False,
                    "reason": "too_few_train_samples",
                    "n_train": len(train_df),
                }
            print(f"{family}: skip residual (n_train={len(train_df)} < {MIN_TRAIN_FOR_RESIDUAL})")
            continue

        X_train = build_features_for_df(train_df, encoder)
        X_val = build_features_for_df(val_df, encoder) if len(val_df) else None
        X_test = build_features_for_df(test_df, encoder) if len(test_df) else None

        tr_rm, tr_a = batch_baseline_predict(baseline, train_df)
        va_rm, va_a = batch_baseline_predict(baseline, val_df) if len(val_df) else (None, None)
        te_rm, te_a = batch_baseline_predict(baseline, test_df) if len(test_df) else (None, None)

        for target_key, col, params, fname in TARGETS:
            y_tr = train_df[col].to_numpy(dtype=np.float32)
            y_base_tr = tr_rm if target_key == "Rm" else tr_a
            residual_tr = y_tr - y_base_tr

            booster = train_xgb_residual(X_train, residual_tr, params)
            booster.save_model(str(expert_dir / fname))

            gate_entry: dict = {"enabled": False, "reason": "no_val_improvement"}

            if len(val_df) and X_val is not None:
                y_va = val_df[col].to_numpy(dtype=np.float32)
                y_base_va = va_rm if target_key == "Rm" else va_a
                res_va = predict_xgb_booster(booster, X_val)
                y_corr_va = y_base_va + res_va
                mae_base = float(np.mean(np.abs(y_va - y_base_va)))
                mae_corr = float(np.mean(np.abs(y_va - y_corr_va)))
                enabled = mae_corr < mae_base
                gate_entry = {
                    "enabled": enabled,
                    "reason": "val_mae_improved" if enabled else "no_val_improvement",
                    f"val_mae_baseline": round(mae_base, 4),
                    f"val_mae_corrected": round(mae_corr, 4),
                }
            else:
                gate_entry["reason"] = "no_val_set"

            gate_config[family][target_key] = gate_entry

            row = {
                "Family": family,
                "Target": target_key,
                "n_train": len(train_df),
                "n_val": len(val_df),
                "n_test": len(test_df),
                "residual_enabled": gate_entry["enabled"],
            }
            if len(test_df) and X_test is not None:
                y_te = test_df[col].to_numpy(dtype=np.float32)
                y_base_te = te_rm if target_key == "Rm" else te_a
                res_te = predict_xgb_booster(booster, X_test)
                y_final = y_base_te + (res_te if gate_entry["enabled"] else 0.0)
                mb = compute_metrics(y_te, y_base_te)
                mf = compute_metrics(y_te, y_final)
                row.update({
                    "test_baseline_r2": mb["r2"],
                    "test_baseline_mae": mb["mae"],
                    "test_residual_r2": mf["r2"],
                    "test_residual_mae": mf["mae"],
                })
            eval_rows.append(row)
            print(
                f"  {family} {target_key}: gate={gate_entry['enabled']} "
                f"val_mae {gate_entry.get('val_mae_baseline', '—')} → {gate_entry.get('val_mae_corrected', '—')}"
            )

    save_json(CORRECTION_DIR / "residual_gate_config.json", gate_config)
    print(f"Wrote {CORRECTION_DIR / 'residual_gate_config.json'}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(eval_rows).to_csv(RESULTS_DIR / "residual_expert_eval.csv", index=False)
    print(f"Wrote {RESULTS_DIR / 'residual_expert_eval.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
