"""
Agent Tool 定义与执行入口（Phase4-Step5）。

Tool：Prediction、Design、SQL（绑定 service）、Experiment（仅 FC schema，Phase5 直调 Qwen）。
见 docs/05_Agent设计.md。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from sqlalchemy.orm import Session

from database.session import SessionLocal
from services import design_service, prediction_service, sql_service

# --- Function Calling schemas（供 Phase5 planner / Qwen 使用）---

TOOL_PREDICT_MATERIAL = {
    "type": "function",
    "function": {
        "name": "predict_material",
        "description": (
            "根据合金成分、工艺文本预测抗拉强度(MPa)与延伸率(%)。"
            "V2 模式下返回 family、moeq 与 pipeline 校正说明。"
            "composition 可为稀疏字典；transition_temperature 可选，未传时服务层使用 882.0。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "composition": {
                    "type": "object",
                    "description": "元素含量(wt%)，键为元素符号如 Ti、Al、V",
                    "additionalProperties": {"type": "number"},
                },
                "process": {
                    "type": "string",
                    "description": "热处理/加工工艺文本",
                },
                "transition_temperature": {
                    "type": "number",
                    "description": "相变温度(°C)，可选",
                },
            },
            "required": ["composition", "process"],
        },
    },
}

TOOL_DESIGN_MATERIAL = {
    "type": "function",
    "function": {
        "name": "design_material",
        "description": (
            "逆向设计：根据目标强度与延伸率，用 CVAE 生成 5 组候选成分，"
            "经性能模型验证后按 total_error 排序，返回 recommended_candidate。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_strength": {
                    "type": "number",
                    "description": "目标抗拉强度(MPa)",
                },
                "target_elongation": {
                    "type": "number",
                    "description": "目标延伸率(%)",
                },
            },
            "required": ["target_strength", "target_elongation"],
        },
    },
}

TOOL_QUERY_DATASET = {
    "type": "function",
    "function": {
        "name": "query_dataset",
        "description": (
            "只读查询钛合金材料数据库统计（titanium_dataset）。"
            "query_type: overview | strength_distribution | elongation_distribution | "
            "element_distribution | search_samples | process_summary | quality"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query_type": {
                    "type": "string",
                    "enum": [
                        "overview",
                        "strength_distribution",
                        "elongation_distribution",
                        "element_distribution",
                        "search_samples",
                        "process_summary",
                        "quality",
                    ],
                    "description": "查询类型",
                },
                "element": {
                    "type": "string",
                    "description": "仅 element_distribution 时可选，如 Al、Mo",
                },
                "strength_min": {
                    "type": "number",
                    "description": "search_samples 时可选，强度下限(MPa)",
                },
                "strength_max": {
                    "type": "number",
                    "description": "search_samples 时可选，强度上限(MPa)",
                },
                "page_size": {
                    "type": "integer",
                    "description": "search_samples 时返回条数，默认 10，最大 20",
                },
            },
            "required": ["query_type"],
        },
    },
}

TOOL_SUGGEST_EXPERIMENT = {
    "type": "function",
    "function": {
        "name": "suggest_experiment",
        "description": (
            "根据候选方案或材料体系生成实验/热处理建议。"
            "Phase5 由 Agent 直调 Qwen 执行，本阶段仅声明 schema。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "context": {
                    "type": "string",
                    "description": "用户问题或待评估的方案描述",
                },
                "candidates_summary": {
                    "type": "string",
                    "description": "可选，逆向设计候选的简要摘要",
                },
            },
            "required": ["context"],
        },
    },
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    TOOL_PREDICT_MATERIAL,
    TOOL_DESIGN_MATERIAL,
    TOOL_QUERY_DATASET,
    TOOL_SUGGEST_EXPERIMENT,
]

TOOL_NAMES: list[str] = [t["function"]["name"] for t in TOOL_SCHEMAS]


def predict_material(
    composition: dict[str, float],
    process: str,
    transition_temperature: float | None = None,
) -> dict[str, Any]:
    """Prediction Tool → prediction_service.predict"""
    return prediction_service.predict(
        composition=composition,
        process=process,
        transition_temperature=transition_temperature,
    )


def design_material(
    target_strength: float,
    target_elongation: float,
) -> dict[str, Any]:
    """Design Tool → design_service.design"""
    return design_service.design(
        target_strength=target_strength,
        target_elongation=target_elongation,
    )


def query_dataset(
    query_type: str,
    element: str | None = None,
    strength_min: float | None = None,
    strength_max: float | None = None,
    page_size: int = 10,
    *,
    db: Session | None = None,
) -> dict[str, Any]:
    """SQL Tool → sql_service 只读统计"""
    own_session = db is None
    if own_session:
        db = SessionLocal()
    try:
        if query_type == "overview":
            return sql_service.get_dataset_overview(db)
        if query_type == "strength_distribution":
            return sql_service.get_strength_distribution(db)
        if query_type == "elongation_distribution":
            return sql_service.get_elongation_distribution(db)
        if query_type == "element_distribution":
            return sql_service.get_element_distribution(db, element=element)
        if query_type == "search_samples":
            return sql_service.search_samples(
                db,
                page=1,
                page_size=min(max(1, page_size), 20),
                strength_min=strength_min,
                strength_max=strength_max,
            )
        if query_type == "process_summary":
            return sql_service.get_process_summary(db)
        if query_type == "quality":
            return sql_service.get_data_quality(db)
        raise ValueError(f"未知 query_type: {query_type}")
    finally:
        if own_session and db is not None:
            db.close()


def suggest_experiment(
    context: str,
    candidates_summary: str | None = None,
) -> dict[str, str]:
    """
    Experiment Tool：由 planner 直调 Qwen（generate_experiment_advice）。
    经 execute_tool 调用时会转发到 planner 逻辑；单独调用时提示使用 /api/chat。
    """
    return {
        "status": "use_chat_api",
        "message": "实验建议请通过 POST /api/chat 由 Agent 调用 Qwen 生成。",
        "context": context,
        "candidates_summary": candidates_summary or "",
    }


_TOOL_EXECUTORS: dict[str, Callable[..., Any]] = {
    "predict_material": predict_material,
    "design_material": design_material,
    "query_dataset": query_dataset,
    "suggest_experiment": suggest_experiment,
}


def execute_tool(
    name: str,
    arguments: dict[str, Any] | str | None = None,
    *,
    db: Session | None = None,
) -> Any:
    """
    按 Tool 名称调度执行（供 Phase5 planner 使用）。

    arguments 可为 dict 或 JSON 字符串。
    query_dataset 可传入 db 会话以复用请求级连接。
    """
    if name not in _TOOL_EXECUTORS:
        raise ValueError(f"未知 Tool: {name}，可选: {', '.join(TOOL_NAMES)}")

    if isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments.strip() else {}
    args = arguments or {}

    if name == "query_dataset":
        return query_dataset(db=db, **args)
    return _TOOL_EXECUTORS[name](**args)
