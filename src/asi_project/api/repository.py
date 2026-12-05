"""Repository predykcji: tryby sql i disabled."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, Protocol

from asi_project.api.settings import ApiSettings


@dataclass(frozen=True)
class PredictionRecord:
    created_at: datetime
    payload: dict[str, Any]
    label: int
    probability: float
    model_version: str


class PredictionRepository(Protocol):
    mode: Literal["sql", "disabled"]

    def save(self, record: PredictionRecord) -> None: ...


class DisabledRepository:
    mode: Literal["disabled"] = "disabled"

    def save(self, record: PredictionRecord) -> None:
        return None


def build_repository(settings: ApiSettings) -> PredictionRepository:
    if settings.persistence_mode == "disabled":
        return DisabledRepository()
    # TODO PR s4/persistence: repozytorium SQL
    raise NotImplementedError("PERSISTENCE_MODE=sql nie jest jeszcze gotowe.")
