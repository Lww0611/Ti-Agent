#!/usr/bin/env python3
"""训练 Family Calibration（Baseline 线性校准）。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from predict.correction_utils import (  # noqa: E402
    CORRECTION_DIR,
    EXPERT_FAMILIES,
    MIN_VAL_FOR_CALIBRATION,
    RESULTS_DIR,
    batch_baseline_predict,
    compute_metrics,
    get_family_splits,
    load_baseline_model,
    load_master_with_split,
    save_json,
)

TARGETS = [("Rm", "Rm"), ("A", "A")]


def _fit_calibration(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    reg = LinearRegression()
    reg.fit(y_pred.reshape(-1, 1), y_true)
    return float(reg.coef_[0]), float(reg.intercept_)


def main() -> int:
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")

    df = load_master_with_split()
    baseline = load_baseline_model()
    config: dict = {}
    eval_rows: list[dict] = []

    for family in EXPERT_FAMILIES:
        config[family] = {}
        splits = get_family_splits(df, family)
        val_df, test_df = splits["val"], splits["test"]

        if len(val_df) == 0 and len(test_df) == 0:
            continue

        val_rm, val_a = batch_baseline_predict(baseline, val_df) if len(val_df) else (np.array([]), np.array([]))
        test_rm, test_a = batch_baseline_predict(baseline, test_df) if len(test_df) else (np.array([]), np.array([]))

        for target_key, col in TARGETS:
            entry: dict = {
                "a": 1.0,
                "b": 0.0,
                "enabled": False,
                "reason": "",
            }

            if len(val_df) < MIN_VAL_FOR_CALIBRATION:
                entry["reason"] = "too_few_val_samples"
                config[family][target_key] = entry
                continue

            y_val = val_df[col].to_numpy(dtype=np.float32)
            y_pred_val = val_rm if target_key == "Rm" else val_a

            a, b = _fit_calibration(y_val, y_pred_val)
            y_cal_val = a * y_pred_val + b
            mae_base = float(np.mean(np.abs(y_val - y_pred_val)))
            mae_cal = float(np.mean(np.abs(y_val - y_cal_val)))

            enabled = mae_cal < mae_base
            entry["a"] = a if enabled else 1.0
            entry["b"] = b if enabled else 0.0
            entry["enabled"] = enabled
            entry["val_mae_baseline"] = round(mae_base, 4)
            entry["val_mae_calibrated"] = round(mae_cal, 4)
            entry["reason"] = "val_mae_improved" if enabled else "no_val_improvement"
            config[family][target_key] = entry

            row = {
                "Family": family,
                "Target": target_key,
                "n_val": len(val_df),
                "n_test": len(test_df),
                "enabled": enabled,
                "a": entry["a"],
                "b": entry["b"],
            }
            if len(test_df):
                y_test = test_df[col].to_numpy(dtype=np.float32)
                y_pred_test = test_rm if target_key == "Rm" else test_a
                y_cal_test = entry["a"] * y_pred_test + entry["b"]
                mb = compute_metrics(y_test, y_pred_test)
                mc = compute_metrics(y_test, y_cal_test)
                row.update({
                    "test_baseline_r2": mb["r2"],
                    "test_baseline_mae": mb["mae"],
                    "test_calibrated_r2": mc["r2"],
                    "test_calibrated_mae": mc["mae"],
                })
            eval_rows.append(row)

    out_path = CORRECTION_DIR / "family_calibration.json"
    save_json(out_path, config)
    print(f"Wrote {out_path}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "family_calibration_eval.csv"
    pd.DataFrame(eval_rows).to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")

    for family in EXPERT_FAMILIES:
        if family not in config:
            continue
        for t in ("Rm", "A"):
            e = config[family].get(t, {})
            print(f"  {family} {t}: enabled={e.get('enabled')} a={e.get('a', 1):.3f} b={e.get('b', 0):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
