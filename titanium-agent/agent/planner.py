"""
Agent 规划器（Phase5）：任务识别、Function Calling 循环、workflow/result 组装。
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy.orm import Session

from agent.prompts import (
    EXPERIMENT_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TOOL_WORKFLOW_STEPS,
    build_chat_messages,
)
from agent.qwen_client import QwenClient, QwenClientError, tool_result_message
from agent.tools import TOOL_SCHEMAS, execute_tool
from config import get_settings
from database.session import get_conversation_history

MAX_TOOL_ROUNDS = 6


class AgentPlannerError(Exception):
    """Agent 规划失败。"""


def _task_type_from_tool(name: str) -> str:
    return {
        "predict_material": "prediction",
        "design_material": "design",
        "query_dataset": "query",
        "suggest_experiment": "experiment",
    }.get(name, "unknown")


def _wrap_tool_result(tool_name: str, raw: Any) -> dict[str, Any]:
    """统一 result 结构，对齐 docs/04。"""
    task = _task_type_from_tool(tool_name)
    if task == "experiment" and isinstance(raw, dict) and "advice" in raw:
        return {"task": task, **raw}
    if task == "prediction" and isinstance(raw, dict):
        return {"task": task, **raw}
    if task == "design" and isinstance(raw, dict):
        return {"task": task, **raw}
    if task == "query" and isinstance(raw, dict):
        return {"task": task, **raw}
    return {"task": task, "data": raw}


def generate_experiment_advice(
    client: QwenClient,
    context: str,
    candidates_summary: str | None = None,
) -> dict[str, str]:
    """Experiment Tool：直调 Qwen，不经 experiment_service。"""
    user_content = f"用户/方案背景：\n{context}"
    if candidates_summary:
        user_content += f"\n\n候选方案摘要：\n{candidates_summary}"

    message = client.chat_completion(
        [
            {"role": "system", "content": EXPERIMENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        tools=None,
    )
    advice = (message.get("content") or "").strip()
    return {
        "task": "experiment",
        "advice": advice,
        "context": context,
    }


def _execute_tool_call(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    db: Session,
    qwen_client: QwenClient,
) -> Any:
    if tool_name == "suggest_experiment":
        return generate_experiment_advice(
            qwen_client,
            context=str(arguments.get("context", "")),
            candidates_summary=arguments.get("candidates_summary"),
        )
    return execute_tool(tool_name, arguments, db=db)


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return json.loads(raw) if raw.strip() else {}
    return {}


def _normalize_tool_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    """统一 OpenAI / DashScope 的 tool_calls 结构。"""
    calls = message.get("tool_calls") or []
    normalized: list[dict[str, Any]] = []
    for tc in calls:
        fn = tc.get("function") or {}
        normalized.append(
            {
                "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                "type": tc.get("type", "function"),
                "function": {
                    "name": fn.get("name", ""),
                    "arguments": fn.get("arguments", "{}"),
                },
            }
        )
    return normalized


def run_chat(
    session_id: str,
    user_message: str,
    db: Session,
    *,
    qwen_client: QwenClient | None = None,
) -> dict[str, Any]:
    """
    执行一轮对话，返回 {workflow, result, assistant_summary}。
    不写库；由 api/chat 调用 save_conversation_turn。
    """
    settings = get_settings()
    client = qwen_client or QwenClient()

    history = get_conversation_history(db, session_id)
    messages = build_chat_messages(
        history_records=history,
        user_message=user_message,
    )

    workflow: list[str] = ["识别任务"]
    last_tool_result: dict[str, Any] | None = None
    tools_used: list[str] = []
    assistant_summary = ""

    for _round in range(MAX_TOOL_ROUNDS):
        try:
            assistant_msg = client.chat_completion(
                messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
            )
        except QwenClientError:
            raise

        tool_calls = _normalize_tool_calls(assistant_msg)
        content = (assistant_msg.get("content") or "").strip()
        if content:
            assistant_summary = content

        if not tool_calls:
            workflow.append("完成响应")
            break

        # 保留带 tool_calls 的 assistant 消息
        messages.append(
            {
                "role": "assistant",
                "content": content or None,
                "tool_calls": tool_calls,
            }
        )

        for tc in tool_calls:
            fn = tc["function"]
            tool_name = fn["name"]
            try:
                args = _parse_tool_arguments(fn.get("arguments"))
            except json.JSONDecodeError as e:
                raise AgentPlannerError(f"Tool 参数 JSON 无效: {fn.get('arguments')}") from e

            if tool_name not in TOOL_WORKFLOW_STEPS:
                raise AgentPlannerError(f"未知 Tool: {tool_name}")

            for step in TOOL_WORKFLOW_STEPS[tool_name]:
                if step not in workflow:
                    workflow.append(step)

            tools_used.append(tool_name)
            try:
                raw = _execute_tool_call(tool_name, args, db=db, qwen_client=client)
            except Exception as e:
                raw = {"error": str(e)}
            last_tool_result = _wrap_tool_result(tool_name, raw)

            messages.append(
                tool_result_message(tc["id"], tool_name, raw)
            )

        # 继续循环，让模型总结或发起新 tool call
    else:
        workflow.append("完成响应（已达最大 Tool 轮次）")

    if last_tool_result is None:
        result: dict[str, Any] = {
            "task": "chat",
            "message": assistant_summary or "已处理您的请求。",
        }
    else:
        result = last_tool_result
        if assistant_summary:
            result["summary"] = assistant_summary

    return {
        "workflow": workflow,
        "result": result,
        "assistant_summary": assistant_summary,
        "tools_used": tools_used,
    }


def serialize_agent_response(workflow: list[str], result: dict[str, Any]) -> str:
    """写入 conversation_history.agent_response。"""
    return json.dumps(
        {"workflow": workflow, "result": result},
        ensure_ascii=False,
    )
