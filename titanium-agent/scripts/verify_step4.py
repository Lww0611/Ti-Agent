#!/usr/bin/env python3
"""Phase4-Step4 验收：design_service + POST /api/design。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_TA_ROOT = Path(__file__).resolve().parent.parent
if str(_TA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TA_ROOT))

from ml_paths import ensure_repo_root_on_path  # noqa: E402

ensure_repo_root_on_path()

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402
from services.constants import full_element_keys  # noqa: E402
from services.design_service import design  # noqa: E402


def main() -> int:
    failed = False

    def ok(name: str, cond: bool, detail: str = "") -> None:
        nonlocal failed
        if not cond:
            failed = True
        mark = "✅" if cond else "❌"
        line = f"{mark} {name}"
        if detail:
            line += f"  ({detail})"
        print(line)

    out = design(target_strength=1000.0, target_elongation=15.0)
    candidates = out["candidates"]
    rec = out["recommended_candidate"]

    ok("返回 5 组 candidates", len(candidates) == 5, f"n={len(candidates)}")
    ok("recommended_candidate 存在", rec is not None)
    ok("recommended rank=1", rec is not None and rec["rank"] == 1)

    ranks = [c["rank"] for c in candidates]
    ok("rank 1..5", ranks == list(range(1, 6)), str(ranks))

    errors = [c["total_error"] for c in candidates]
    ok("total_error 升序", errors == sorted(errors), str(errors))

    comp = candidates[0]["composition"]
    ok("composition 22 元素", len(comp) == 22 and set(comp.keys()) == set(full_element_keys()))

    ok(
        "含 predicted_strength / elongation",
        all(
            k in candidates[0]
            for k in (
                "predicted_strength",
                "predicted_elongation",
                "strength_error",
                "elongation_error",
                "total_error",
            )
        ),
    )

    client = TestClient(app)
    r = client.post(
        "/api/design",
        json={"target_strength": 1000, "target_elongation": 15},
    )
    ok("POST /api/design 200", r.status_code == 200, str(r.status_code))
    if r.status_code == 200:
        body = r.json()
        ok("API 5 candidates", len(body.get("candidates", [])) == 5)
        ok(
            "API recommended rank 1",
            body.get("recommended_candidate", {}).get("rank") == 1,
        )

    print("recommended:", json.dumps(rec, ensure_ascii=False)[:500], "...")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
