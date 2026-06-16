"""POST /api/chat — Agent 对话（Qwen Function Calling）。"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from agent.planner import (
    AgentPlannerError,
    run_chat,
    serialize_agent_response,
)
from agent.qwen_client import QwenClientError
from database.session import get_db, save_conversation_turn
from schemas import ChatRequest, ChatResponse

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    try:
        outcome = run_chat(
            session_id=request.session_id,
            user_message=request.message,
            db=db,
        )
    except QwenClientError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except AgentPlannerError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent 处理失败: {e}") from e

    workflow = outcome["workflow"]
    result = outcome["result"]

    agent_response = serialize_agent_response(workflow, result)
    save_conversation_turn(
        db,
        session_id=request.session_id,
        user_message=request.message,
        agent_response=agent_response,
    )

    return ChatResponse(workflow=workflow, result=result)
