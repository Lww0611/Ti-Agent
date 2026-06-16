#!/usr/bin/env python3
"""Phase4-Step3 验收：constraints JSON、常量、CVAE 采样、成分补零。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_TA_ROOT = Path(__file__).resolve().parent.parent
if str(_TA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TA_ROOT))

from ml_paths import ensure_repo_root_on_path  # noqa: E402

ensure_repo_root_on_path()

from config import get_settings  # noqa: E402
from inverse.cvae_generator import CompositionGenerator  # noqa: E402
from services.constants import (  # noqa: E402
    CVAE_ELEMENTS,
    DESIGN_VERIFY_TRANSITION_TEMPERATURE,
    PLATFORM_EXTRA_ELEMENTS,
    expand_composition_to_platform,
    full_element_keys,
    load_cvae_constraints,
)


def main() -> int:
    failed = False
    settings = get_settings()

    def ok(name: str, cond: bool, detail: str = "") -> None:
        nonlocal failed
        if not cond:
            failed = True
        mark = "✅" if cond else "❌"
        line = f"{mark} {name}"
        if detail:
            line += f"  ({detail})"
        print(line)

    ok(
        "element_constraints.json 存在",
        settings.cvae_constraints_path.is_file(),
        str(settings.cvae_constraints_path),
    )

    constraints = load_cvae_constraints()
    ok(
        "constraints 覆盖 14 元素",
        set(constraints.keys()) == set(CVAE_ELEMENTS),
        f"keys={list(constraints.keys())}",
    )

    ok("CVAE_ELEMENTS 长度=14", len(CVAE_ELEMENTS) == 14)
    ok("PLATFORM_EXTRA_ELEMENTS 长度=8", len(PLATFORM_EXTRA_ELEMENTS) == 8)
    ok(
        "full_element_keys 长度=22",
        len(full_element_keys()) == 22,
    )

    ok(
        "DESIGN_VERIFY_PROCESS 配置",
        settings.design_verify_process == "as-received",
    )
    ok(
        "DESIGN_VERIFY_TRANSITION_TEMPERATURE",
        DESIGN_VERIFY_TRANSITION_TEMPERATURE == 882.0,
    )

    gen = CompositionGenerator(
        ckpt_path=str(settings.cvae_ckpt),
        scaler_path=str(settings.cvae_scaler),
        device="cpu",
    )
    ok(
        "CVAE meta elements 与 CVAE_ELEMENTS 一致",
        list(gen.elements) == CVAE_ELEMENTS,
        str(gen.elements),
    )

    samples = gen.sample_compositions(
        constraints=constraints,
        target_strength=[900.0, 1000.0],
        target_elongation=[12.0, 16.0],
        n_samples=5,
    )
    ok("CVAE 采样 5 组", len(samples) == 5, f"n={len(samples)}")

    sample0 = samples[0]
    ok(
        "采样结果为 14 元素键",
        set(sample0.keys()) == set(CVAE_ELEMENTS),
    )

    expanded = expand_composition_to_platform(sample0)
    ok(
        "expand 后 22 元素",
        len(expanded) == 22,
        f"keys={sorted(expanded.keys())}",
    )
    for ele in PLATFORM_EXTRA_ELEMENTS:
        if expanded.get(ele) != 0.0:
            ok(f"补零 {ele}", False)
            break
    else:
        ok("PLATFORM_EXTRA_ELEMENTS 均为 0.0", True)

    design_svc = (_TA_ROOT / "services" / "design_service.py").read_text(encoding="utf-8")
    ok(
        "未开始 design_service 实现",
        "def design" not in design_svc and "CompositionGenerator" not in design_svc,
        "仍为 stub",
    )

    print("sample[0]:", json.dumps(sample0, ensure_ascii=False))
    print("expanded[0]:", json.dumps(expanded, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
