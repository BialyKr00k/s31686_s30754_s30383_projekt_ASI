"""Testy API."""

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from asi_project.api import app as app_module
from asi_project.api.app import create_app
from asi_project.api.repository import DisabledRepository, build_repository
from asi_project.api.schemas import PredictRequest
from asi_project.api.settings import ApiSettings
from asi_project.config import load_project_config


def test_healthz_works_without_token(client) -> None:
    response = client.get("/healthz")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["persistence"] == "disabled"
    assert body["model_version"].startswith("dummy-")


def test_predict_returns_label_probability_and_model_version(client, headers, valid_payload):
    response = client.post("/predict", json=valid_payload, headers=headers)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"label", "probability", "model_version"}
    assert body["label"] == 0
    assert body["probability"] == pytest.approx(0.25)
    assert body["model_version"] == client.get("/healthz").json()["model_version"]


@pytest.mark.parametrize(
    ("drop", "changes"),
    [
        ("Status", {}),
        (None, {"Seconds of Use": "dużo"}),
        (None, {"Charge Amount": 12}),
        (None, {"Customer Value": 830.6}),
    ],
    ids=["missing-field", "wrong-type", "out-of-range", "excluded-feature"],
)
def test_predict_rejects_invalid_input_with_422(client, headers, valid_payload, drop, changes):
    payload = {**valid_payload, **changes}
    payload.pop(drop, None)

    assert client.post("/predict", json=payload, headers=headers).status_code == 422


@pytest.mark.parametrize("token_headers", [{}, {"X-API-Key": "zly-token"}], ids=["none", "wrong"])
def test_predict_requires_valid_token(client, valid_payload, token_headers) -> None:
    response = client.post("/predict", json=valid_payload, headers=token_headers)

    assert response.status_code == 401


def test_model_is_loaded_once_for_many_requests(client, headers, valid_payload, loader) -> None:
    for _ in range(3):
        assert client.post("/predict", json=valid_payload, headers=headers).status_code == 200

    assert loader.calls == 1


def test_disabled_mode_predicts_without_saving(client, headers, valid_payload, settings) -> None:
    database = Path(settings.database_url.removeprefix("sqlite:///"))

    response = client.post("/predict", json=valid_payload, headers=headers)

    assert response.status_code == 200
    assert isinstance(build_repository(settings), DisabledRepository)
    assert not database.exists()


def test_predict_passes_record_to_repository(
    settings,
    loader,
    headers,
    valid_payload,
    memory_repository,
) -> None:
    app = create_app(settings, model_loader=loader, repository=memory_repository)
    with TestClient(app) as client:
        body = client.post("/predict", json=valid_payload, headers=headers).json()
        assert client.get("/healthz").json()["persistence"] == "sql"

    assert len(memory_repository.records) == 1
    record = memory_repository.records[0]
    assert record.payload == valid_payload
    assert (record.label, record.model_version) == (body["label"], body["model_version"])
    assert record.probability == pytest.approx(body["probability"])


def test_predict_runs_input_normalization(client, headers, valid_payload, monkeypatch) -> None:
    calls = []
    original = app_module.normalize_input

    def spy(frame):
        calls.append(frame)
        return original(frame)

    monkeypatch.setattr(app_module, "normalize_input", spy)

    assert client.post("/predict", json=valid_payload, headers=headers).status_code == 200
    assert len(calls) == 1


def test_predict_writes_one_json_log_line_without_secret(
    client,
    headers,
    valid_payload,
    caplog,
) -> None:
    with caplog.at_level(logging.INFO, logger="asi_project.api"):
        client.post("/predict", json=valid_payload, headers=headers)

    lines = [record.getMessage() for record in caplog.records if record.name == "asi_project.api"]
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["event"] == "prediction"
    assert {"model_version", "label", "probability", "latency_ms", "persistence"} <= set(entry)
    assert headers["X-API-Key"] not in lines[0]


def test_request_schema_matches_model_features() -> None:
    aliases = {field.alias for field in PredictRequest.model_fields.values()}

    assert aliases == set(load_project_config().model_features)


def test_settings_require_api_key(monkeypatch, package_dir) -> None:
    monkeypatch.delenv("API_KEY", raising=False)

    with pytest.raises(ValidationError):
        ApiSettings(_env_file=None, model_dir=package_dir)


def test_env_example_lists_all_settings(repo_root) -> None:
    text = (repo_root / ".env.example").read_text(encoding="utf-8")
    names = {line.split("=")[0] for line in text.splitlines() if "=" in line}

    assert {name.upper() for name in ApiSettings.model_fields} <= names
