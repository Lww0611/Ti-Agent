"""
SQLAlchemy 实体。

表：titanium_dataset、conversation_history（每 session 最近 20 条，见 docs/03_数据库设计.md）。
"""

from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Float, Index, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# 与 docs/03、docs/07 一致的 22 个元素列名
ELEMENT_COLUMNS = [
    "Ti", "Mo", "Al", "Sn", "V", "Zr", "Cr", "Nb", "Ta", "Fe",
    "W", "Si", "O", "C", "N", "H", "Ni", "Cu", "B", "Mn", "Y", "Zn",
]


class Base(DeclarativeBase):
    pass


class TitaniumDataset(Base):
    """材料样本表 titanium_dataset。"""

    __tablename__ = "titanium_dataset"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)

    Ti: Mapped[float | None] = mapped_column(Float, nullable=True)
    Mo: Mapped[float | None] = mapped_column(Float, nullable=True)
    Al: Mapped[float | None] = mapped_column(Float, nullable=True)
    Sn: Mapped[float | None] = mapped_column(Float, nullable=True)
    V: Mapped[float | None] = mapped_column(Float, nullable=True)
    Zr: Mapped[float | None] = mapped_column(Float, nullable=True)
    Cr: Mapped[float | None] = mapped_column(Float, nullable=True)
    Nb: Mapped[float | None] = mapped_column(Float, nullable=True)
    Ta: Mapped[float | None] = mapped_column(Float, nullable=True)
    Fe: Mapped[float | None] = mapped_column(Float, nullable=True)
    W: Mapped[float | None] = mapped_column(Float, nullable=True)
    Si: Mapped[float | None] = mapped_column(Float, nullable=True)
    O: Mapped[float | None] = mapped_column(Float, nullable=True)
    C: Mapped[float | None] = mapped_column(Float, nullable=True)
    N: Mapped[float | None] = mapped_column(Float, nullable=True)
    H: Mapped[float | None] = mapped_column(Float, nullable=True)
    Ni: Mapped[float | None] = mapped_column(Float, nullable=True)
    Cu: Mapped[float | None] = mapped_column(Float, nullable=True)
    B: Mapped[float | None] = mapped_column(Float, nullable=True)
    Mn: Mapped[float | None] = mapped_column(Float, nullable=True)
    Y: Mapped[float | None] = mapped_column(Float, nullable=True)
    Zn: Mapped[float | None] = mapped_column(Float, nullable=True)

    transition_temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    process: Mapped[str | None] = mapped_column(Text, nullable=True)
    strength: Mapped[float | None] = mapped_column(Float, nullable=True)
    elongation: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str | None] = mapped_column(String(255), nullable=True)

    def to_composition_dict(self) -> dict[str, float]:
        """导出 22 元素成分字典（供服务层 / API 使用）。"""
        result: dict[str, float] = {}
        for name in ELEMENT_COLUMNS:
            value = getattr(self, name)
            if value is not None:
                result[name] = float(value)
        return result


class ConversationHistory(Base):
    """会话历史表 conversation_history。"""

    __tablename__ = "conversation_history"
    __table_args__ = (
        Index("ix_conversation_history_session_id", "session_id"),
        Index("ix_conversation_history_session_create_time", "session_id", "create_time"),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False)
    user_message: Mapped[str] = mapped_column(Text, nullable=False)
    agent_response: Mapped[str] = mapped_column(Text, nullable=False)
    create_time: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        server_default=func.now(),
    )
