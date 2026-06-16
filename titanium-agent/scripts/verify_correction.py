#!/usr/bin/env python3
"""验证 Baseline Correction Pipeline。用法：cd titanium-agent && python scripts/verify_correction.py"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")

from ml_paths import ensure_repo_root_on_path  # noqa: E402

ensure_repo_root_on_path()

from predict.correction_pipeline import correction_artifacts_ready, get_correction_pipeline  # noqa: E402
from predict.correction_utils import CORRECTION_DIR, ROUTER_CONFIG_NAME, load_json  # noqa: E402


def main() -> int:
    from predict.correction_utils import CORRECTION_DIR, ROUTER_CONFIG_NAME, load_json

    assert correction_artifacts_ready(), "correction artifacts missing"
    router_path = CORRECTION_DIR / ROUTER_CONFIG_NAME
    if router_path.is_file():
        cfg = load_json(router_path)
        assert cfg, "router config empty"
    else:
        cal = load_json(CORRECTION_DIR / "family_calibration.json")
        gate = load_json(CORRECTION_DIR / "residual_gate_config.json")
        assert cal and gate

    pipeline = get_correction_pipeline()
    sample = {
        "composition": {"Ti": 90.0, "Al": 6.0, "V": 4.0},
        "process": "Solution: 950°C for 1h, WQ. Aging: 540°C for 4h, AC.",
    }
    result = pipeline.predict(sample["composition"], sample["process"])
    print(json.dumps(result, ensure_ascii=False, indent=2))

    assert "strength" in result and "elongation" in result
    assert result.get("family") in {"Alpha", "AlphaBeta", "NearBeta", "HighOxygen"}
    assert "pipeline" in result and "reasoning" in result["pipeline"]
    print("\nverify_correction: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
