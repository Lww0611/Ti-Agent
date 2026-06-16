#!/usr/bin/env python3
"""Phase4-Step5/6 验收：Tool 绑定 + 文档/清单。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_TA_ROOT = Path(__file__).resolve().parent.parent
_REPO = _TA_ROOT.parent
if str(_TA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TA_ROOT))

from ml_paths import REPO_ROOT, ensure_repo_root_on_path  # noqa: E402

ensure_repo_root_on_path()

from agent.tools import (  # noqa: E402
    TOOL_NAMES,
    TOOL_SCHEMAS,
    execute_tool,
    predict_material,
)
from config import get_settings  # noqa: E402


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

    ok("TOOL_SCHEMAS 数量=4", len(TOOL_SCHEMAS) == 4)
    ok(
        "Tool 名称齐全",
        set(TOOL_NAMES)
        == {"predict_material", "design_material", "query_dataset", "suggest_experiment"},
    )

    pred = predict_material(
        composition={"Al": 6, "V": 4},
        process="solution 950C 1h WQ",
    )
    ok(
        "execute predict_material",
        abs(pred["strength"] - 935.07) < 0.1 and abs(pred["elongation"] - 14.28) < 0.1,
        json.dumps(pred),
    )

    exp = execute_tool(
        "suggest_experiment",
        {"context": "测试", "candidates_summary": ""},
    )
    ok("suggest_experiment 占位", exp.get("status") == "deferred")

    ok("element_constraints.json", settings.cvae_constraints_path.is_file())
    ok("strength_xgb.json", (settings.bert_xgb_weights_dir / "strength_xgb.json").is_file())
    ok("cvae_composition.pt", settings.cvae_ckpt.is_file())
    ok("REPO_ROOT", REPO_ROOT == _REPO.resolve())

    readme = _TA_ROOT / "models" / "README.md"
    text = readme.read_text(encoding="utf-8")
    ok("models/README 提及 predict/", "predict/" in text and "cvae_composition.pt" in text)

    doc08 = _REPO / "docs" / "08_阶段四模型接入检查清单.md"
    doc08_text = doc08.read_text(encoding="utf-8")
    ok("08 清单 Phase4 结论", "Phase4 完成" in doc08_text)
    ok("08 清单已勾选", doc08_text.count("☑") >= 15)

    # SQL Tool：无 DB 时可能失败，不阻塞 Phase4
    try:
        overview = execute_tool("query_dataset", {"query_type": "overview"})
        ok("query_dataset overview", "total_samples" in overview, str(overview.get("total_samples")))
    except Exception as e:
        print(f"⚠️  query_dataset 跳过（需 MySQL）: {e}")

    print("=" * 60)
    print("Step5/6 核心项完成（design_material 见 verify_step4.py）")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
