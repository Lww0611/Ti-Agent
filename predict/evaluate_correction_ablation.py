#!/usr/bin/env python3
"""Ablation: Baseline / Calibration / Residual / Cal+Res / Expert on val and test."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from predict.correction_eval_core import (  # noqa: E402
    annotate_best_method,
    best_method_by_val,
    evaluate_family_split,
    load_legacy_calibration,
    load_legacy_gate,
    load_router_config,
)
from predict.correction_utils import (  # noqa: E402
    EXPERT_FAMILIES,
    RESULTS_DIR,
    get_family_splits,
    load_baseline_model,
    load_expert_model,
    load_master_with_split,
)
from predict.material_family import FAMILY_TO_EXPERT_DIR

REPORT_PATH = REPO_ROOT / "docs" / "reports" / "Correction_Ablation_Report.md"


def build_report(val_df: pd.DataFrame, test_df: pd.DataFrame) -> str:
    lines = [
        "# Correction Ablation Report",
        "",
        "> 全局 split（seed=42, 80/10/10）；Ablation 模式下各方法均强制启用（不受 gate 限制）",
        "",
        "## 1. Validation Ablation（MAE）",
        "",
        "| Family | Target | Baseline | Calibration | Residual | Cal+Res | Expert | Best (val) |",
        "|--------|--------|----------|-------------|----------|---------|--------|------------|",
    ]
    for _, r in val_df.iterrows():
        lines.append(
            f"| {r['Family']} | {r['Target']} | {r['Baseline_MAE']:.2f} | "
            f"{r['Calibration_MAE']:.2f} | {r['Residual_MAE']:.2f} | "
            f"{r['Calibration_Residual_MAE']:.2f} | {r['Original_Expert_MAE']:.2f} | "
            f"{r['Best_Method_By_Val']} |"
        )

    lines += [
        "",
        "## 2. Test Ablation（MAE）",
        "",
        "| Family | Target | Baseline | Calibration | Residual | Cal+Res | Expert | Best (val) | Test best MAE |",
        "|--------|--------|----------|-------------|----------|---------|--------|------------|---------------|",
    ]
    for _, r in test_df.iterrows():
        lines.append(
            f"| {r['Family']} | {r['Target']} | {r['Baseline_MAE']:.2f} | "
            f"{r['Calibration_MAE']:.2f} | {r['Residual_MAE']:.2f} | "
            f"{r['Calibration_Residual_MAE']:.2f} | {r['Original_Expert_MAE']:.2f} | "
            f"{r['Best_Method_By_Val']} | {r['Best_Method_Test_MAE']:.2f} |"
        )

    lines += ["", "## 3. 解读", ""]
    for family, target in [("Alpha", "Rm"), ("NearBeta", "Rm"), ("NearBeta", "A")]:
        vr = val_df[(val_df["Family"] == family) & (val_df["Target"] == target)]
        if len(vr) == 0:
            continue
        r = vr.iloc[0]
        cal_gain = r["Baseline_MAE"] - r["Calibration_MAE"]
        res_gain = r["Baseline_MAE"] - r["Residual_MAE"]
        full_gain = r["Baseline_MAE"] - r["Calibration_Residual_MAE"]
        lines.append(
            f"- **{family} {target}** (val): Calibration Δ={cal_gain:.2f}, "
            f"Residual Δ={res_gain:.2f}, Cal+Res Δ={full_gain:.2f}"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")

    master = load_master_with_split()
    baseline = load_baseline_model()
    encoder = baseline.encoder
    calibration = load_legacy_calibration()
    gate = load_legacy_gate()
    router = load_router_config()

    val_rows: list[dict] = []
    test_rows: list[dict] = []

    for family in EXPERT_FAMILIES:
        splits = get_family_splits(master, family)
        expert = load_expert_model(family)
        subdir = FAMILY_TO_EXPERT_DIR[family]
        router_family = router.get(family, {})

        for split_name, split_df in [("val", splits["val"]), ("test", splits["test"])]:
            rows = evaluate_family_split(
                family,
                split_df,
                split_name,
                baseline,
                expert,
                encoder,
                subdir,
                calibration.get(family, {}),
                gate.get(family, {}),
                router_family,
                ablation_mode=True,
            )
            if split_name == "val":
                val_rows.extend(rows)
            else:
                test_rows.extend(rows)

    val_df = pd.DataFrame(annotate_best_method(val_rows))
    test_df = pd.DataFrame(best_method_by_val(val_rows, test_rows))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.concat([val_df, test_df], ignore_index=True)
    csv_path = RESULTS_DIR / "correction_ablation_eval.csv"
    out.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report(val_df, test_df), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
