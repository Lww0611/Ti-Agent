#!/usr/bin/env python3
"""Multi-seed stability evaluation for Baseline Correction router."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from predict.correction_gating import (  # noqa: E402
    MULTISEED_WIN_RATE_THRESHOLD,
    compute_improvement,
    should_enable_correction,
    thresholds_for_target,
)
from predict.correction_train_core import (  # noqa: E402
    TARGETS,
    apply_router_to_arrays,
    build_router_config,
)
from predict.correction_utils import (  # noqa: E402
    CORRECTION_DIR,
    EXPERT_FAMILIES,
    RESULTS_DIR,
    ROUTER_CONFIG_NAME,
    assign_global_split,
    batch_baseline_predict,
    build_features_for_df,
    get_family_splits,
    load_baseline_model,
    load_json,
    load_master_with_split,
    save_json,
    train_xgb_residual,
)
from predict.correction.residual import clip_bounds, residual_stats, scale_residual
from predict.material_family import FAMILY_TO_EXPERT_DIR

SEEDS = [0, 1, 2, 3, 4, 42, 3407]
REPORT_PATH = REPO_ROOT / "docs" / "reports" / "Correction_Stability_Report.md"


def _train_booster_for_seed(
    baseline,
    train_df: pd.DataFrame,
    target_key: str,
    col: str,
    params: dict,
) -> object | None:
    from predict.correction_gating import MIN_TRAIN_FOR_RESIDUAL

    if len(train_df) < MIN_TRAIN_FOR_RESIDUAL:
        return None
    encoder = baseline.encoder
    X_train = build_features_for_df(train_df, encoder)
    tr_rm, tr_a = batch_baseline_predict(baseline, train_df)
    y_tr = train_df[col].to_numpy(dtype=np.float32)
    base_tr = tr_rm if target_key == "Rm" else tr_a
    residual_tr = y_tr - base_tr
    stats = residual_stats(residual_tr)
    scaled_tr = scale_residual(residual_tr, stats["residual_mean"], stats["residual_std"])
    return train_xgb_residual(X_train, scaled_tr, params)


def evaluate_seed(df: pd.DataFrame, baseline, seed: int) -> list[dict]:
    df_seed = df.copy()
    df_seed["split"] = assign_global_split(len(df_seed), seed=seed)
    router = build_router_config(df_seed, baseline, save_models=False, verbose=False)
    rows: list[dict] = []

    for family in EXPERT_FAMILIES:
        splits = get_family_splits(df_seed, family)
        test_df = splits["test"]
        train_df = splits["train"]
        if len(test_df) == 0:
            continue

        encoder = baseline.encoder
        X_test = build_features_for_df(test_df, encoder)

        for target_key, col, params, _fname in TARGETS:
            cfg = router.get(family, {}).get(target_key, {})
            y_true = test_df[col].to_numpy(dtype=np.float32)
            bl_rm, bl_a = batch_baseline_predict(baseline, test_df)
            y_base = bl_rm if target_key == "Rm" else bl_a

            booster = _train_booster_for_seed(baseline, train_df, target_key, col, params)
            _, mae_base, mae_router = apply_router_to_arrays(
                y_base, y_true, cfg, booster, X_test
            )
            win = mae_router < mae_base
            abs_imp, rel_imp = compute_improvement(mae_base, mae_router)

            rows.append({
                "Seed": seed,
                "Family": family,
                "Target": target_key,
                "Method": cfg.get("method", "baseline"),
                "Val_Enabled": cfg.get("enabled", False),
                "Baseline_MAE": mae_base,
                "Router_MAE": mae_router,
                "Win": win,
                "Abs_Improvement": abs_imp,
                "Rel_Improvement": rel_imp,
            })
    return rows


def apply_stability_to_router(
    router: dict,
    summary_df: pd.DataFrame,
) -> dict:
    """Disable correction when multi-seed stability checks fail."""
    for _, r in summary_df.iterrows():
        family, target = r["Family"], r["Target"]
        entry = router.get(family, {}).get(target)
        if not entry:
            continue
        val_enabled = bool(entry.get("enabled", False))
        stable = bool(r["Stable"])
        entry["enabled"] = val_enabled and stable
        entry["stability"] = {
            "win_rate": round(float(r["Win_Rate"]), 4),
            "win_count": int(r["Win_Count"]),
            "total_seeds": int(r["Total_Seeds"]),
            "mean_abs_improvement": round(float(r["Mean_Abs_Improvement"]), 4),
            "mean_rel_improvement": round(float(r["Mean_Rel_Improvement"]), 4),
            "stable": stable,
            "val_gated": val_enabled,
        }
        if val_enabled and not stable:
            entry["reason"] = "multiseed_stability_failed"
    return router


def summarize(rows_df: pd.DataFrame) -> pd.DataFrame:
    summary = []
    seed42 = rows_df[rows_df["Seed"] == 42]
    for (family, target), grp in rows_df.groupby(["Family", "Target"]):
        wins = int(grp["Win"].sum())
        total = len(grp)
        mean_abs = float(grp["Abs_Improvement"].mean())
        mean_rel = float(grp["Rel_Improvement"].mean())
        s42 = seed42[(seed42["Family"] == family) & (seed42["Target"] == target)]
        enabled_val42 = bool(s42["Val_Enabled"].iloc[0]) if len(s42) else False
        min_rel, min_abs = thresholds_for_target(target)
        stable = (
            wins / total >= MULTISEED_WIN_RATE_THRESHOLD
            and mean_abs >= min_abs
            and mean_rel >= min_rel
        )
        summary.append({
            "Family": family,
            "Target": target,
            "Selected_Method": grp["Method"].mode().iloc[0],
            "Mean_MAE": float(grp["Router_MAE"].mean()),
            "Std_MAE": float(grp["Router_MAE"].std()),
            "Mean_Baseline_MAE": float(grp["Baseline_MAE"].mean()),
            "Mean_R2": np.nan,
            "Std_R2": np.nan,
            "Win_Count": wins,
            "Total_Seeds": total,
            "Win_Rate": wins / total,
            "Mean_Abs_Improvement": mean_abs,
            "Mean_Rel_Improvement": mean_rel,
            "Val_Enabled_Seed42": enabled_val42,
            "Stable": stable,
        })
    return pd.DataFrame(summary)


def build_report(summary_df: pd.DataFrame) -> str:
    lines = [
        "# Correction Stability Report",
        "",
        f"> Multi-seed evaluation (seeds={SEEDS}); fixed baseline, varying split only",
        "",
        "| Family | Target | Method | Win Rate | Mean Δ MAE | Stable | Val42 Enabled |",
        "|--------|--------|--------|----------|------------|--------|---------------|",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['Family']} | {r['Target']} | {r['Selected_Method']} | "
            f"{r['Win_Rate']:.0%} | {r['Mean_Abs_Improvement']:.2f} | "
            f"{'是' if r['Stable'] else '否'} | {'是' if r['Val_Enabled_Seed42'] else '否'} |"
        )
    lines += [
        "",
        "## 稳定启用规则",
        "",
        f"- Win rate ≥ {MULTISEED_WIN_RATE_THRESHOLD:.0%}",
        "- Mean absolute & relative improvement ≥ target thresholds",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")

    df = load_master_with_split()
    baseline = load_baseline_model()

    all_rows: list[dict] = []
    for seed in SEEDS:
        print(f"Seed {seed} …")
        all_rows.extend(evaluate_seed(df, baseline, seed))

    rows_df = pd.DataFrame(all_rows)
    summary_df = summarize(rows_df)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    detail_path = RESULTS_DIR / "correction_multiseed_detail.csv"
    summary_path = RESULTS_DIR / "correction_multiseed_summary.csv"
    rows_df.to_csv(detail_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    print(f"Wrote {detail_path}")
    print(f"Wrote {summary_path}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(build_report(summary_df), encoding="utf-8")
    print(f"Wrote {REPORT_PATH}")

    router_path = CORRECTION_DIR / ROUTER_CONFIG_NAME
    if router_path.is_file():
        router = load_json(router_path)
        router = apply_stability_to_router(router, summary_df)
        save_json(router_path, router)
        print(f"Updated {router_path} with stability gating")

    for _, r in summary_df.iterrows():
        print(
            f"  {r['Family']} {r['Target']}: win_rate={r['Win_Rate']:.0%} "
            f"stable={r['Stable']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
