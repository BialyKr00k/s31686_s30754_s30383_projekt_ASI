"""Fixture'y testów API."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier

from asi_project.api.app import create_app
from asi_project.api.settings import ApiSettings
from asi_project.config import load_project_config
from asi_project.model_package import load_model_package, save_model_package

API_KEY = "test-key"

VALID_PAYLOAD = {
    "Call Failure": 25,
    "Complains": 0,
    "Subscription Length": 38,
    "Charge Amount": 3,
    "Seconds of Use": 15140,
    "Frequency of use": 225,
    "Frequency of SMS": 54,
    "Distinct Called Numbers": 32,
    "Age Group": 3,
    "Tariff Plan": 1,
    "Status": 1,
}


class CountingLoader:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, package_dir):
        self.calls += 1
        return load_model_package(package_dir)


class MemoryRepository:
    mode = "sql"

    def __init__(self) -> None:
        self.records = []

    def save(self, record) -> None:
        self.records.append(record)


@pytest.fixture
def package_dir(tmp_path):
    # Dummy: zawsze 0, P(1) = 0.25
    features = list(load_project_config().model_features)
    X = pd.DataFrame([VALID_PAYLOAD] * 4).loc[:, features]
    model = DummyClassifier(strategy="prior").fit(X, [0, 1, 0, 0])
    return save_model_package(
        tmp_path / "package",
        model,
        features=features,
        target="Churn",
        positive_class="1",
        metrics={"f1": 0.0},
        fingerprint="test-fingerprint",
        extra_metadata={"experiment": "dummy"},
    )


@pytest.fixture
def settings(package_dir, tmp_path):
    return ApiSettings(
        _env_file=None,
        api_key=API_KEY,
        model_dir=package_dir,
        persistence_mode="disabled",
        database_url=f"sqlite:///{tmp_path / 'predictions.db'}",
    )


@pytest.fixture
def loader():
    return CountingLoader()


@pytest.fixture
def client(settings, loader):
    with TestClient(create_app(settings, model_loader=loader)) as test_client:
        yield test_client


@pytest.fixture
def headers():
    return {"X-API-Key": API_KEY}


@pytest.fixture
def valid_payload():
    return dict(VALID_PAYLOAD)


@pytest.fixture
def memory_repository():
    return MemoryRepository()
