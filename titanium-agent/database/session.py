"""数据库引擎、会话工厂与建表工具。"""

from collections.abc import Generator

from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import Session, sessionmaker

from config import get_settings
from database.models import Base, ConversationHistory

_settings = get_settings()

engine = create_engine(
    _settings.database_url,
    pool_pre_ping=True,
    pool_recycle=3600,
)

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI 依赖：请求级数据库会话。"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """根据 ORM 元数据创建表（开发环境）。"""
    Base.metadata.create_all(bind=engine)


def save_conversation_turn(
    db: Session,
    session_id: str,
    user_message: str,
    agent_response: str,
) -> ConversationHistory:
    """
    写入一轮对话，并按 session_id 保留最近 N 条（默认 20）。

    删除策略：同一 session 下按 create_time 升序，删除超出上限的最旧记录。
    """
    limit = get_settings().conversation_history_limit

    record = ConversationHistory(
        session_id=session_id,
        user_message=user_message,
        agent_response=agent_response,
    )
    db.add(record)
    db.flush()

    ids_to_keep = db.scalars(
        select(ConversationHistory.id)
        .where(ConversationHistory.session_id == session_id)
        .order_by(ConversationHistory.create_time.desc(), ConversationHistory.id.desc())
        .limit(limit)
    ).all()

    if ids_to_keep:
        db.execute(
            delete(ConversationHistory).where(
                ConversationHistory.session_id == session_id,
                ConversationHistory.id.not_in(ids_to_keep),
            )
        )

    db.commit()
    db.refresh(record)
    return record


def get_conversation_history(
    db: Session,
    session_id: str,
) -> list[ConversationHistory]:
    """按 create_time 升序返回某会话的全部历史（已裁剪后最多 20 条）。"""
    return list(
        db.scalars(
            select(ConversationHistory)
            .where(ConversationHistory.session_id == session_id)
            .order_by(ConversationHistory.create_time.asc(), ConversationHistory.id.asc())
        ).all()
    )


def delete_conversation_by_session(db: Session, session_id: str) -> int:
    """删除某会话全部历史，返回删除行数。"""
    result = db.execute(
        delete(ConversationHistory).where(ConversationHistory.session_id == session_id)
    )
    db.commit()
    return result.rowcount or 0
