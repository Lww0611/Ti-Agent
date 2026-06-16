#!/usr/bin/env python3
"""Train Baseline Correction pipeline and emit router_correction_config.json."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT))

from predict.correction_train_core import build_router_config  # noqa: E402
from predict.correction_utils import (  # noqa: E402
    CORRECTION_DIR,
    EXPERT_FAMILIES,
    RESULTS_DIR,
    ROUTER_CONFIG_NAME,
    load_baseline_model,
    load_master_with_split,
    save_json,
)


def main() -> int:
    import os

    os.environ.setdefault("OMP_NUM_THREADS", "1")

    df = load_master_with_split()
    baseline = load_baseline_model()
    router = build_router_config(df, baseline, save_models=True, verbose=True)

    out_path = CORRECTION_DIR / ROUTER_CONFIG_NAME
    save_json(out_path, router)
    print(f"Wrote {out_path}")

    rows = []
    for family in EXPERT_FAMILIES:
        for target_key in ("Rm", "A"):
            e = router.get(family, {}).get(target_key, {})
            rows.append({
                "Family": family,
                "Target": target_key,
                "Selected_Method": e.get("method", "baseline"),
                "Enabled": e.get("enabled", False),
                "Val_Baseline_MAE": e.get("val", {}).get("baseline_mae"),
                "Val_Method_MAE": e.get("val", {}).get("method_mae"),
                "Val_Abs_Improvement": e.get("val", {}).get("absolute_improvement"),
                "Val_Rel_Improvement": e.get("val", {}).get("relative_improvement"),
            })
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "correction_router_train_summary.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
