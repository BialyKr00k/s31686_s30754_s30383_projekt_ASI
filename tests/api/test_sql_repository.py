"""Testy trwałego zapisu predykcji do tymczasowej bazy SQLite."""

from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from asi_project.api.app import create_app
from asi_project.api.repository import PredictionRecord
from asi_project.api.sql_repository import Prediction, SqlRepository


def read_prediction(database_url: str) -> Prediction:
    # Osobne połączenie widzi tylko zatwierdzone zapisy.
    with Session(create_engine(database_url, poolclass=NullPool)) as session:
        return session.scalars(select(Prediction)).one()


def test_sql_repository_saves_prediction(tmp_path, valid_payload) -> None:
    database_url = f"sqlite:///{tmp_path / 'api' / 'predictions.db'}"
    repository = SqlRepository(database_url)
    record = PredictionRecord(
        created_at=datetime(2026, 1, 2, 12, 30, tzinfo=UTC),
        payload=valid_payload,
        label=1,
        probability=0.85,
        model_version="test-1234567",
    )

    repository.save(record)

    saved = read_prediction(database_url)
    # SQLite przechowuje czas UTC bez informacji o strefie.
    assert saved.created_at.replace(tzinfo=UTC) == record.created_at
    assert saved.payload == record.payload
    assert saved.label == record.label
    assert saved.probability == pytest.approx(record.probability)
    assert saved.model_version == record.model_version


def test_predict_saves_prediction_in_sql_mode(settings, headers, valid_payload) -> None:
    settings.persistence_mode = "sql"
    with TestClient(create_app(settings)) as client:
        assert client.get("/healthz").json()["persistence"] == "sql"
        response = client.post("/predict", json=valid_payload, headers=headers)

    assert response.status_code == 200
    body = response.json()
    saved = read_prediction(settings.database_url)
    assert saved.payload == valid_payload
    assert saved.label == body["label"]
    assert saved.probability == pytest.approx(body["probability"])
    assert saved.model_version == body["model_version"]
