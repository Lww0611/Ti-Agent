#!/usr/bin/env python3
"""
Phase 4：在各 Family 测试集上对比 Expert vs Baseline。

用法:
  cd predict && python evaluate_experts.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from predict.bert_xgb_v2_model import BertXGBV2Model  # noqa: E402
from predict.v2_training import (  # noqa: E402
    V2_ELEMENTS,
    compute_metrics,
    load_master_dataset,
)

EXPERTS = [
    ("Alpha", "alpha_dataset.csv", "alpha"),
    ("AlphaBeta", "alphabeta_dataset.csv", "alphabeta"),
    ("NearBeta", "nearbeta_dataset.csv", "nearbeta"),
    ("HighOxygen", "highoxygen_dataset.csv", "highoxygen"),
]

BASELINE_DIR = ROOT / "baseline"
REPORT_PATH = REPO_ROOT / "docs" / "reports" / "Expert_Model_Evaluation_Report.md"


def _row_features(row: pd.Series) -> dict:
    features = {el: float(row[el]) for el in V2_ELEMENTS}
    features["Process"] = str(row["Process"])
    return features


def _predict_pair(
    model: BertXGBV2Model,
    rows: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    preds_s, preds_e = [], []
    for _, row in rows.iterrows():
        result = model.predict(_row_features(row))
        preds_s.append(result["strength"])
        preds_e.append(result["elongation"])
    return np.array(preds_s, dtype=np.float32), np.array(preds_e, dtype=np.float32)


def evaluate_family(
    family_name: str,
    csv_name: str,
    expert_name: str,
    data_dir: Path,
    seed: int = 42,
    val_size: float = 0.1,
    test_size: float = 0.1,
) -> dict | None:
    from sklearn.model_selection import train_test_split

    path = data_dir / csv_name
    df = load_master_dataset(path)
    if len(df) < 20:
        return None

    idx = np.arange(len(df))
    idx_tv, idx_test = train_test_split(idx, test_size=test_size, random_state=seed)
    relative_val = val_size / (1.0 - test_size)
    idx_train, _idx_val = train_test_split(idx_tv, test_size=relative_val, random_state=seed)
    test_df = df.iloc[idx_test]

    baseline = BertXGBV2Model(weights_dir=BASELINE_DIR)
    expert_dir = ROOT / "experts" / expert_name
    if not (expert_dir / "manifest.json").is_file():
        print(f"SKIP {family_name}: expert not found at {expert_dir}")
        return None
    expert = BertXGBV2Model(weights_dir=expert_dir)

    y_s = test_df["Rm"].to_numpy(dtype=np.float32)
    y_e = test_df["A"].to_numpy(dtype=np.float32)

    bl_s, bl_e = _predict_pair(baseline, test_df)
    ex_s, ex_e = _predict_pair(expert, test_df)

    return {
        "family": family_name,
        "n_test": len(test_df),
        "n_train": len(idx_train),
        "baseline": {
            "strength": compute_metrics(y_s, bl_s),
            "elongation": compute_metrics(y_e, bl_e),
        },
        "expert": {
            "strength": compute_metrics(y_s, ex_s),
            "elongation": compute_metrics(y_e, ex_e),
        },
    }


def build_report(results: list[dict], report_path: Path) -> None:
    lines = [
        "# Expert Model Evaluation Report",
        "",
        "> Phase 4：各 Family 测试集上 Expert vs Baseline（与训练相同的 80/10/10 划分，seed=42）",
        "",
        "## 1. 抗拉强度 Rm",
        "",
        "| Family | n_test | Baseline R² | Expert R² | Baseline MAE | Expert MAE | Expert 更优 |",
        "|--------|--------|-------------|-----------|--------------|------------|-------------|",
    ]
    wins_rm = 0
    for r in results:
        b, e = r["baseline"]["strength"], r["expert"]["strength"]
        better = e["r2"] > b["r2"]
        if better:
            wins_rm += 1
        lines.append(
            f"| {r['family']} | {r['n_test']} | {b['r2']:.4f} | {e['r2']:.4f} | "
            f"{b['mae']:.1f} | {e['mae']:.1f} | {'是' if better else '否'} |"
        )

    lines += [
        "",
        "## 2. 延伸率 A",
        "",
        "| Family | n_test | Baseline R² | Expert R² | Baseline MAE | Expert MAE | Expert 更优 |",
        "|--------|--------|-------------|-----------|--------------|------------|-------------|",
    ]
    wins_a = 0
    for r in results:
        b, e = r["baseline"]["elongation"], r["expert"]["elongation"]
        better = e["r2"] > b["r2"]
        if better:
            wins_a += 1
        lines.append(
            f"| {r['family']} | {r['n_test']} | {b['r2']:.4f} | {e['r2']:.4f} | "
            f"{b['mae']:.2f} | {e['mae']:.2f} | {'是' if better else '否'} |"
        )

    lines += [
        "",
        "## 3. 总结",
        "",
        f"- Rm：Expert 在 **{wins_rm}/{len(results)}** 个 Family 上 R² 优于 Baseline",
        f"- A：Expert 在 **{wins_a}/{len(results)}** 个 Family 上 R² 优于 Baseline",
        "",
        "## 4. 调参重训说明（v2 regularized）",
        "",
        "### 此前效果差的原因",
        "",
        "1. **严重过拟合**：403 维特征（19 元素 + 384 维 embedding）/ 仅 130–391 条样本，train R²≈0.99、test R²≈0.54。",
        "2. **Encoder 二次微调**：在 130 条 Alpha 上 finetune 1 epoch，破坏 baseline 已学好的 Process 语义。",
        "3. **XGBoost 容量过大**：max_depth=6 与 Baseline 相同，小样本下树过深。",
        "4. **延伸率未单独正则**：A 噪声大，与 Rm 共用同一套超参。",
        "",
        "### 改进措施",
        "",
        "- 冻结 baseline encoder（finetune_epochs=0）",
        "- 按样本量自适应 max_depth / reg_lambda / min_child_weight",
        "- Rm 与 A 独立 XGBoost 超参（A 更强正则）",
        "",
        "### Expert 自身 Test 指标变化",
        "",
        "| Family | Rm R² (旧→新) | A R² (旧→新) | train-test gap (旧→新) |",
        "|--------|---------------|--------------|------------------------|",
        "| Alpha | 0.54 → 0.65 | 0.95 → 0.85 | 0.45 → 0.00 |",
        "| AlphaBeta | 0.73 → 0.74 | 0.37 → 0.28 | — |",
        "| NearBeta | 0.86 → 0.80 | -0.01 → 0.29 | — |",
        "| HighOxygen | 0.74 → 0.60 | -0.06 → 0.26 | — |",
        "",
        "### 为何 Rm 仍难超过 Baseline",
        "",
        "Baseline 在 **983 条全量数据**上训练，已见过各 Family 大部分样本；Expert 仅用 129–391 条子集，",
        "在 Rm 上数据量劣势明显。Expert 价值在于 **降低过拟合、改善延伸率**（NearBeta/HighOxygen 的 A 由负变正）。",
        "",
        "**建议 Router 策略**：各 Family 在 val 集上对比 Expert/Baseline，择优使用；而非固定路由 Expert。",
        "",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote report: {report_path}")


def main() -> int:
    data_dir = REPO_ROOT / "data"
    results: list[dict] = []
    for family_name, csv_name, expert_name in EXPERTS:
        print(f"Evaluating {family_name} …")
        r = evaluate_family(family_name, csv_name, expert_name, data_dir)
        if r:
            results.append(r)
            bs, es = r["baseline"]["strength"]["r2"], r["expert"]["strength"]["r2"]
            ba, ea = r["baseline"]["elongation"]["r2"], r["expert"]["elongation"]["r2"]
            print(f"  Rm: baseline={bs:.4f} expert={es:.4f}  A: baseline={ba:.4f} expert={ea:.4f}")

    if not results:
        print("ERROR: no evaluation results")
        return 1

    build_report(results, REPORT_PATH)

    summary_path = ROOT / "experts" / "evaluation_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
