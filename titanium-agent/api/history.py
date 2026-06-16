"""GET / DELETE /api/history/{session_id} — 会话历史（第三阶段完整实现）。"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from database.session import delete_conversation_by_session, get_conversation_history, get_db
from schemas import HistoryDeleteResponse, HistoryListResponse, HistoryRecord

router = APIRouter(prefix="/history", tags=["history"])


@router.get("/{session_id}", response_model=HistoryListResponse)
def list_history(session_id: str, db: Session = Depends(get_db)) -> HistoryListResponse:
    """
    返回指定会话的历史记录。

    排序：按 create_time 升序（最早在前，便于前端按时间线展示）。
    """
    rows = get_conversation_history(db, session_id)
    return HistoryListResponse(
        session_id=session_id,
        records=[HistoryRecord.model_validate(row) for row in rows],
    )


@router.delete("/{session_id}", response_model=HistoryDeleteResponse)
def remove_history(session_id: str, db: Session = Depends(get_db)) -> HistoryDeleteResponse:
    """删除指定会话下的全部历史记录。"""
    deleted_count = delete_conversation_by_session(db, session_id)
    return HistoryDeleteResponse(
        deleted=True,
        session_id=session_id,
        deleted_count=deleted_count,
    )
