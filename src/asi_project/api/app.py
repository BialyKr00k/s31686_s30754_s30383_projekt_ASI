"""API predykcji churnu.

Uruchomienie: uvicorn asi_project.api.app:create_app --factory --port 8000
"""

import json
import logging
import secrets
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request, status

from asi_project.api.repository import PredictionRecord, PredictionRepository, build_repository
from asi_project.api.schemas import HealthResponse, PredictRequest, PredictResponse
from asi_project.api.settings import ApiSettings
from asi_project.data import normalize_input
from asi_project.model_package import load_model_package, predict_with_proba

ModelLoader = Callable[[Path], tuple[Any, dict[str, Any]]]

logger = logging.getLogger("asi_project.api")


def _setup_logger() -> None:
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def model_version(metadata: dict[str, Any]) -> str:
    experiment = metadata.get("experiment", "model")
    sha = str(metadata.get("git_sha", "unknown"))[:7]
    return f"{experiment}-{sha}"


def create_app(
    settings: ApiSettings | None = None,
    *,
    model_loader: ModelLoader = load_model_package,
    repository: PredictionRepository | None = None,
) -> FastAPI:
    settings = settings or ApiSettings()
    _setup_logger()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # model wczytywany raz, przy starcie
        model, metadata = model_loader(settings.model_dir)
        app.state.model = model
        app.state.features = list(metadata["features"])
        app.state.model_version = model_version(metadata)
        app.state.repository = repository or build_repository(settings)
        yield

    app = FastAPI(title="ASI: predykcja churnu", lifespan=lifespan)

    def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        expected = settings.api_key.get_secret_value().encode()
        if x_api_key is None or not secrets.compare_digest(x_api_key.encode(), expected):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Brak albo zły API key.")

    @app.get("/healthz")
    def healthz(request: Request) -> HealthResponse:
        state = request.app.state
        return HealthResponse(
            status="ok",
            model_version=state.model_version,
            persistence=state.repository.mode,
        )

    @app.post("/predict", dependencies=[Depends(require_api_key)])
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        state = request.app.state
        start = time.perf_counter()

        payload = body.model_dump(by_alias=True)
        rows = normalize_input(pd.DataFrame([payload]))
        labels, probabilities = predict_with_proba(state.model, rows, state.features)
        response = PredictResponse(
            label=int(labels[0]),
            probability=float(probabilities[0]),
            model_version=state.model_version,
        )

        state.repository.save(
            PredictionRecord(
                created_at=datetime.now(UTC),
                payload=payload,
                label=response.label,
                probability=response.probability,
                model_version=response.model_version,
            ),
        )
        logger.info(
            json.dumps(
                {
                    "event": "prediction",
                    "time": datetime.now(UTC).isoformat(),
                    "model_version": response.model_version,
                    "label": response.label,
                    "probability": round(response.probability, 4),
                    "persistence": state.repository.mode,
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                },
            ),
        )
        return response

    return app
