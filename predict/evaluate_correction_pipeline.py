#!/usr/bin/env python3
"""Evaluate gated router pipeline vs ablation baselines on test set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from predict.correction.calibration import apply_calibration  # noqa: E402
from predict.correction.residual import apply_residual_correction  # noqa: E402
from predict.correction_eval_core import (  # noqa: E402
    _load_residual_booster,
    best_method_by_val,
    evaluate_family_split,
    load_router_config,
)
from predict.correction_utils import (  # noqa: E402
    EXPERT_FAMILIES,
    RESULTS_DIR,
    batch_baseline_predict,
    build_features_for_df,
    compute_metrics,
    get_family_splits,
    load_baseline_model,
    load_expert_model,
    load_master_with_split,
)
from predict.material_family import FAMILY_TO_EXPERT_DIR

REPORT_PATH = REPO_ROOT / "docs" / "reports" / "Baseline_Correction_Report.md"


def _apply_router_prediction(
    split_df: pd.DataFrame,
    baseline,
    encoder,
    family: str,
    router_family: dict,
) -> tuple[np.ndarray, np.ndarray]:
    X = build_features_for_df(split_df, encoder)
    bl_rm, bl_a = batch_baseline_predict(baseline, split_df)

    out_rm = bl_rm.copy()
    out_a = bl_a.copy()

    for target_key, col_arr in [("Rm", out_rm), ("A", out_a)]:
        cfg = router_family.get(target_key, {})
        if not cfg.get("enabled"):
            continue
        cal = cfg.get("calibration", {"type": "none"})
        res = cfg.get("residual", {"enabled": False})
        y = apply_calibration(col_arr, cal)
        if res.get("enabled"):
            booster = _load_residual_booster(FAMILY_TO_EXPERT_DIR[family], target_key)
            y = apply_residual_correction(y, booster, X, res)
        if target_key == "Rm":
            out_rm = y
        else:
            out_a = np.maximum(y, 0.0)
    return out_rm, out_a


def build_report(df: pd.DataFrame, report_path: Path) -> None:
    wins = 0
    total = len(df)
    focus = [("NearBeta", "A"), ("HighOxygen", "A"), ("Alpha", "Rm")]
    focus_wins = 0

    lines = [
        "# Baseline Correction Report",
        "",
        "> 全局 split（seed=42, 80/10/10）；Router 由 val set 选型，test 仅报告",
        "",
        "## 1. Router vs Baseline（Test MAE）",
        "",
        "| Family | Target | Enabled | Method | Baseline MAE | Router MAE | Improvement |",
        "|--------|--------|---------|--------|--------------|------------|-------------|",
    ]
    for _, r in df.iterrows():
        improved = r["Router_MAE"] < r["Baseline_MAE"]
        if improved:
            wins += 1
        if (r["Family"], r["Target"]) in focus and improved:
            focus_wins += 1
        lines.append(
            f"| {r['Family']} | {r['Target']} | {'是' if r['Enabled'] else '否'} | "
            f"{r['Selected_Method']} | {r['Baseline_MAE']:.2f} | {r['Router_MAE']:.2f} | "
            f"{'是' if improved else '否'} |"
        )

    lines += [
        "",
        "## 2. Ablation 参考（Test MAE）",
        "",
        "| Family | Target | Cal+Res MAE | Expert MAE | Best (val) |",
        "|--------|--------|-------------|------------|------------|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['Family']} | {r['Target']} | {r['Calibration_Residual_MAE']:.2f} | "
            f"{r['Original_Expert_MAE']:.2f} | {r['Best_Method_By_Val']} |"
        )

    lines += [
        "",
        "## 3. 总结",
        "",
        f"- Router 优于 Baseline：**{wins}/{total}** 个 Family×Target",
        f"- 重点关注项（NearBeta A / HighOxygen A / Alpha Rm）改善：**{focus_wins}/3**",
        "",
        "## 4. 结论",
        "",
        "Baseline correction 在部分 Family×Target 上带来了初步改善。"
        "Family-specific information 在当前数据规模下更适合作为 global baseline 的 correction signal，"
        "而不是独立预测器。Router 仅在校验集改善达到相对与绝对双阈值时启用 correction。",
        "",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")

    master = load_master_with_split()
    baseline = load_baseline_model()
    encoder = baseline.encoder
    router = load_router_config()

    if not router:
        print("ERROR: run train_correction_pipeline.py first")
        return 1

    ablation_rows: list[dict] = []
    pipeline_rows: list[dict] = []

    for family in EXPERT_FAMILIES:
        test_df = get_family_splits(master, family)["test"]
        if len(test_df) == 0:
            continue
        expert = load_expert_model(family)
        subdir = FAMILY_TO_EXPERT_DIR[family]
        router_family = router.get(family, {})

        val_df = get_family_splits(master, family)["val"]
        val_ab = evaluate_family_split(
            family, val_df, "val", baseline, expert, encoder, subdir,
            router_family=router_family, ablation_mode=True,
        )
        ab_rows = evaluate_family_split(
            family, test_df, "test", baseline, expert, encoder, subdir,
            router_family=router_family, ablation_mode=True,
        )
        ab_rows = best_method_by_val(val_ab, ab_rows)
        ablation_rows.extend(ab_rows)

        router_rm, router_a = _apply_router_prediction(
            test_df, baseline, encoder, family, router_family
        )
        y_rm = test_df["Rm"].to_numpy(dtype=np.float32)
        y_a = test_df["A"].to_numpy(dtype=np.float32)
        bl_rm, bl_a = batch_baseline_predict(baseline, test_df)
        m_rm = compute_metrics(y_rm, router_rm)
        m_a = compute_metrics(y_a, router_a)
        mb_rm = compute_metrics(y_rm, bl_rm)
        mb_a = compute_metrics(y_a, bl_a)

        for target, y_true, y_router, y_bl, m, mb, ab in [
            ("Rm", y_rm, router_rm, bl_rm, m_rm, mb_rm, ab_rows[0]),
            ("A", y_a, router_a, bl_a, m_a, mb_a, ab_rows[1]),
        ]:
            cfg = router_family.get(target, {})
            pipeline_rows.append({
                "Family": family,
                "Target": target,
                "n_test": len(test_df),
                "Selected_Method": cfg.get("method", "baseline"),
                "Enabled": cfg.get("enabled", False),
                "Val_Baseline_MAE": cfg.get("val", {}).get("baseline_mae"),
                "Val_Method_MAE": cfg.get("val", {}).get("method_mae"),
                "Val_Abs_Improvement": cfg.get("val", {}).get("absolute_improvement"),
                "Val_Rel_Improvement": cfg.get("val", {}).get("relative_improvement"),
                "Baseline_MAE": mb["mae"],
                "Router_MAE": m["mae"],
                "Test_Improvement": mb["mae"] - m["mae"],
                "Calibration_Residual_MAE": ab["Calibration_Residual_MAE"],
                "Original_Expert_MAE": ab["Original_Expert_MAE"],
                "Best_Method_By_Val": ab.get("Best_Method_By_Val", ""),
            })
            print(
                f"{family} {target}: enabled={cfg.get('enabled')} "
                f"baseline={mb['mae']:.2f} router={m['mae']:.2f}"
            )

    result_df = pd.DataFrame(pipeline_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "correction_pipeline_eval.csv"
    result_df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}")

    build_report(result_df, REPORT_PATH)
    print(f"Wrote {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
