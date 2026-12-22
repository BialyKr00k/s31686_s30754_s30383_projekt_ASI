# Obraz API predykcji churnu (Sprint 4). Bez condy, bez sekretów i adresów w obrazie.
#   docker build -f docker/api.Dockerfile -t asi-api:s4 .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1: biblioteka OpenMP wymagana przez LightGBM.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Najpierw zależności: ta warstwa zmienia się rzadko, więc Docker bierze ją z cache.
COPY constraints.txt ./
COPY requirements/api.txt requirements/api.txt
RUN python -m pip install -r requirements/api.txt -c constraints.txt

# Kod usługi.
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --no-deps .

# Pakiet modelu produkcyjnego (model + metadata.json) wbudowany w obraz.
COPY data/06_models/packages/ag_gbm /app/model
ENV MODEL_DIR=/app/model

# Usługa nie działa jako root; /var/lib/asi to miejsce na wolumen z bazą SQLite.
RUN useradd --create-home appuser \
    && mkdir -p /var/lib/asi \
    && chown appuser /var/lib/asi
USER appuser

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn asi_project.api.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000}"]
