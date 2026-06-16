#!/usr/bin/env python3
"""验证 V2 Baseline 模型权重与推理。用法：cd titanium-agent && python scripts/verify_baseline.py"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO_ROOT))

from ml_paths import ensure_repo_root_on_path  # noqa: E402

ensure_repo_root_on_path()

from predict.bert_xgb_v2_model import BertXGBV2Model  # noqa: E402
from predict.v2_training import V2_ELEMENTS  # noqa: E402

BASELINE_DIR = REPO_ROOT / "predict" / "baseline"
MASTER_CSV = REPO_ROOT / "data" / "master_dataset.csv"


def _row_to_features(row) -> dict:
    features = {el: float(row[el]) for el in V2_ELEMENTS}
    features["Process"] = str(row["Process"])
    return features


def main() -> int:
    manifest_path = BASELINE_DIR / "manifest.json"
    if not manifest_path.is_file():
        print(f"ERROR: manifest not found: {manifest_path}")
        print("Run: cd predict && python train_baseline.py")
        return 1

    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)

    assert manifest.get("n_samples") == 983, f"expected 983 samples, got {manifest.get('n_samples')}"
    assert "test" in manifest.get("metrics", {}), "manifest missing test metrics"

    print("Loading baseline model …")
    model = BertXGBV2Model(weights_dir=BASELINE_DIR)

    import pandas as pd

    df = pd.read_csv(MASTER_CSV)
    families = df["Family"].unique().tolist()
    samples = []
    for fam in families:
        sub = df[df["Family"] == fam]
        if len(sub):
            samples.append(sub.iloc[0])

    print(f"\n=== Sample predictions ({len(samples)} families) ===")
    for row in samples:
        features = _row_to_features(row)
        result = model.predict(features)
        print(
            f"  [{row['Family']}] "
            f"Rm: pred={result['strength']:.1f} true={row['Rm']:.1f} | "
            f"A: pred={result['elongation']:.1f} true={row['A']:.1f}"
        )

    test_metrics = manifest["metrics"]["test"]
    print("\n=== Test metrics (from manifest) ===")
    for key, label in [("strength", "Rm"), ("elongation", "A")]:
        m = test_metrics[key]
        print(f"  {label}: R²={m['r2']:.4f}  MAE={m['mae']:.2f}  RMSE={m['rmse']:.2f}")
        assert -1.0 <= m["r2"] <= 1.0, f"R² out of range for {label}"
        assert m["mae"] >= 0 and m["rmse"] >= 0

    print("\nverify_baseline: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
