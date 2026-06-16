#!/usr/bin/env python3
"""Phase4-Step2 验收：prediction_service + 预验证样例数值。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_TA_ROOT = Path(__file__).resolve().parent.parent
if str(_TA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TA_ROOT))

from ml_paths import ensure_repo_root_on_path  # noqa: E402

ensure_repo_root_on_path()

from services.prediction_service import predict  # noqa: E402


def main() -> int:
    out = predict(
        composition={"Al": 6, "V": 4},
        process="solution 950C 1h WQ",
        transition_temperature=None,
    )
    print(json.dumps(out, ensure_ascii=False))

    ok = (
        900 <= out["strength"] <= 970
        and 10 <= out["elongation"] <= 20
        and abs(out["strength"] - 935.07) < 0.1
        and abs(out["elongation"] - 14.28) < 0.1
    )
    if not ok:
        print("FAIL: 数值与预验证不一致", file=sys.stderr)
        return 1
    print("OK: Step2 冒烟通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
