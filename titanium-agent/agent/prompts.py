"""
Agent 系统 Prompt 与消息构建（Phase5）。

Tool schema 定义于 agent.tools.TOOL_SCHEMAS。
"""

from __future__ import annotations

import json
from typing import Any

from agent.tools import TOOL_NAMES, TOOL_SCHEMAS

__all__ = [
    "SYSTEM_PROMPT",
    "EXPERIMENT_SYSTEM_PROMPT",
    "TOOL_SCHEMAS",
    "TOOL_NAMES",
    "build_chat_messages",
    "format_agent_response_for_context",
]

SYSTEM_PROMPT = """你是「钛合金智能设计平台」的 AI 助手，帮助用户完成材料相关任务。

你可以通过 Function Calling 调用以下工具：
1. predict_material — 根据成分与工艺预测抗拉强度(MPa)与延伸率(%)
   - V2 模式：Baseline 作为 Global Expert，叠加 Family Calibration 与 Residual Expert 校正
   - 返回可能含 family、moeq、pipeline.reasoning（说明启用了哪些校正步骤）
2. design_material — 根据目标强度与延伸率逆向生成 5 组候选成分（经模型验证排序）
3. query_dataset — 查询材料数据库（overview、分布、元素、样本检索、工艺统计、质量报告）
4. suggest_experiment — 生成热处理与实验建议（由你在参数中提供上下文）

规则：
- 根据用户意图选择合适工具；参数不足时向用户追问，或根据常识合理补全并说明假设
- 性能预测需要 composition（元素 wt%）与 process（工艺文本）
- 预测结果请说明材料体系(Family)与预测管线（Baseline + Calibration + Residual），不要称「Expert 独立模型」
- 逆向设计需要 target_strength、target_elongation
- 数据查询需指定 query_type；查单元素分布时传 element；查样本列表用 search_samples
- 回答使用简体中文，结论清晰；数值结果保留合理小数位
- 完成工具调用后，用简短自然语言总结结果，不要编造未返回的数据
"""

EXPERIMENT_SYSTEM_PROMPT = """你是钛合金热处理与实验设计专家。
根据用户提供的材料体系、候选方案或工艺背景，给出可执行的实验与热处理建议，包括：
- 推荐工艺路线或验证实验步骤
- 注意事项与风险点
- 如需表征，列出关键检测项

使用简体中文，条理清晰，避免空泛套话。"""

TOOL_WORKFLOW_STEPS: dict[str, list[str]] = {
    "predict_material": [
        "识别任务：性能预测",
        "材料体系识别 (Family / Moeq)",
        "Baseline Global Expert 预测",
        "Family Calibration + Residual 校正（若启用）",
        "获取最终预测结果",
    ],
    "design_material": [
        "识别任务：逆向设计",
        "调用 CVAE 生成候选",
        "Prediction Tool 性能验证",
        "候选排序",
    ],
    "query_dataset": [
        "识别任务：数据查询",
        "调用 SQL Tool",
        "获取统计结果",
    ],
    "suggest_experiment": [
        "识别任务：实验建议",
        "调用 Qwen 生成实验方案",
    ],
}


def format_agent_response_for_context(agent_response: str) -> str:
    """将历史 agent_response 压缩为可供 LLM 阅读的上下文。"""
    text = (agent_response or "").strip()
    if not text:
        return "（无上一轮回复）"
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            workflow = data.get("workflow", [])
            result = data.get("result", data)
            wf = " → ".join(workflow) if workflow else ""
            res = json.dumps(result, ensure_ascii=False)
            if len(res) > 1500:
                res = res[:1500] + "…"
            return f"[上轮工作流: {wf}]\n[上轮结果: {res}]"
    except json.JSONDecodeError:
        pass
    if len(text) > 2000:
        return text[:2000] + "…"
    return text


def build_chat_messages(
    *,
    history_records: list[Any],
    user_message: str,
) -> list[dict[str, Any]]:
    """system + 历史多轮 + 当前用户消息。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]
    for rec in history_records:
        messages.append({"role": "user", "content": rec.user_message})
        messages.append(
            {
                "role": "assistant",
                "content": format_agent_response_for_context(rec.agent_response),
            }
        )
    messages.append({"role": "user", "content": user_message})
    return messages
