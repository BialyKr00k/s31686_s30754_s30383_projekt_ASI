"""Zapis predykcji przez SQLAlchemy."""

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import JSON, DateTime, create_engine, make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import NullPool, StaticPool

if TYPE_CHECKING:
    from asi_project.api.repository import PredictionRecord


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    label: Mapped[int]
    probability: Mapped[float]
    model_version: Mapped[str]


class SqlRepository:
    mode: Literal["sql"] = "sql"

    def __init__(self, database_url: str) -> None:
        url = make_url(database_url)
        if url.get_backend_name() != "sqlite":
            engine = create_engine(url)
        elif url.database in (None, "", ":memory:"):
            # Wątki FastAPI muszą korzystać z tej samej bazy w pamięci.
            engine = create_engine(
                url, poolclass=StaticPool, connect_args={"check_same_thread": False}
            )
        else:
            Path(url.database).parent.mkdir(parents=True, exist_ok=True)
            engine = create_engine(url, poolclass=NullPool)

        Base.metadata.create_all(engine)
        self._sessions = sessionmaker(engine)

    def save(self, record: "PredictionRecord") -> None:
        with self._sessions.begin() as session:
            session.add(
                Prediction(
                    created_at=record.created_at,
                    payload=record.payload,
                    label=record.label,
                    probability=record.probability,
                    model_version=record.model_version,
                )
            )
