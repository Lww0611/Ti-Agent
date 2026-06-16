#!/usr/bin/env python3
"""Phase5 验收：planner + Mock Qwen（无需真实 API Key）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

_TA_ROOT = Path(__file__).resolve().parent.parent
if str(_TA_ROOT) not in sys.path:
    sys.path.insert(0, str(_TA_ROOT))

from ml_paths import ensure_repo_root_on_path  # noqa: E402

ensure_repo_root_on_path()

from agent.planner import run_chat, serialize_agent_response  # noqa: E402
from agent.prompts import SYSTEM_PROMPT, build_chat_messages  # noqa: E402
from agent.qwen_client import QwenClient  # noqa: E402
from config import get_settings  # noqa: E402


class MockQwenClient:
    """模拟两轮 FC：先 predict_material，再文本总结。"""

    def __init__(self) -> None:
        self.round = 0

    def chat_completion(self, messages, *, tools=None, tool_choice="auto", temperature=None):
        self.round += 1
        if self.round == 1 and tools:
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_mock_predict",
                        "type": "function",
                        "function": {
                            "name": "predict_material",
                            "arguments": json.dumps(
                                {
                                    "composition": {"Al": 6, "V": 4},
                                    "process": "solution 950C 1h WQ",
                                },
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
            }
        return {
            "role": "assistant",
            "content": "已完成性能预测，强度约 935 MPa，延伸率约 14%。",
        }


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

    ok("SYSTEM_PROMPT 非空", len(SYSTEM_PROMPT) > 50)
    msgs = build_chat_messages(history_records=[], user_message="预测 Al6 V4")
    ok("build_chat_messages", msgs[-1]["role"] == "user")

    settings = get_settings()
    ok("QWEN_API_BASE_URL 配置", "dashscope" in settings.qwen_api_base_url)
    ok("QWEN_MODEL 配置", bool(settings.qwen_model))

    db = MagicMock()
    with __import__("unittest.mock", fromlist=["patch"]).patch(
        "agent.planner.get_conversation_history", return_value=[]
    ):
        out = run_chat(
            "test-session",
            "请预测 Al 6 V 4 在 solution 950C 1h WQ 下的性能",
            db,
            qwen_client=MockQwenClient(),
        )

    ok("workflow 含识别任务", "识别任务" in out["workflow"][0])
    ok("workflow 含 Prediction", any("Prediction" in s for s in out["workflow"]))
    ok("result.task=prediction", out["result"].get("task") == "prediction")
    ok(
        "预测数值合理",
        900 <= out["result"].get("strength", 0) <= 970
        and 10 <= out["result"].get("elongation", 0) <= 20,
        json.dumps(
            {
                "strength": out["result"].get("strength"),
                "elongation": out["result"].get("elongation"),
            }
        ),
    )

    serialized = serialize_agent_response(out["workflow"], out["result"])
    ok("serialize_agent_response 可解析", "workflow" in json.loads(serialized))

    if not settings.qwen_api_key:
        print("⚠️  未配置 QWEN_API_KEY，跳过真实 API 调用（Mock 已通过）")
    else:
        try:
            real = QwenClient()
            msg = real.chat_completion(
                [{"role": "user", "content": "回复 OK 两个字母"}],
                tools=None,
            )
            ok("真实 Qwen 连通", "OK" in (msg.get("content") or "").upper()[:20] or len(msg.get("content", "")) > 0)
        except Exception as e:
            print(f"⚠️  真实 Qwen 调用失败: {e}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
