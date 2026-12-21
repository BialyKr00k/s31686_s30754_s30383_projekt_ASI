"""Wspólny smoke test API (Sprint 4 → 6): ten sam skrypt na kontenerze, compose i Cloud Run.

Ścieżka: /healthz → tryb persistence → /predict bez tokenu (401) → /predict z tokenem →
kontrakt odpowiedzi → w trybie sql przybywa rekord w bazie; w trybie disabled zapisu nie wymagamy.

Użycie (token z env API_KEY, nigdy w argumentach ani w repo):
    python scripts/smoke_api.py --container asi-api                # lokalny kontener, tryb sql
    python scripts/smoke_api.py --base-url https://adres-uslugi    # tryb disabled (np. Cloud Run)
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Any

SMOKE_PAYLOAD = {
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

# Liczy rekordy tą samą konfiguracją, z której korzysta usługa (DATABASE_URL kontenera).
COUNT_CODE = (
    "from sqlalchemy import create_engine, func, select;"
    "from asi_project.api.settings import ApiSettings;"
    "from asi_project.api.sql_repository import Prediction;"
    "engine = create_engine(ApiSettings().database_url);"
    "print(engine.connect().execute(select(func.count()).select_from(Prediction)).scalar())"
)


class SmokeFailure(Exception):
    """Smoke test nie przeszedł."""


def call(
    base_url: str,
    path: str,
    *,
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 30.0,
) -> tuple[int, Any]:
    """Wysyła żądanie i zwraca (kod HTTP, treść JSON)."""
    headers = {"Content-Type": "application/json"}
    if api_key is not None:
        headers["X-API-Key"] = api_key
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(base_url.rstrip("/") + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        body = error.read().decode(errors="replace")
        try:
            return error.code, json.loads(body)
        except json.JSONDecodeError:
            return error.code, body
    except (urllib.error.URLError, TimeoutError) as error:
        raise SmokeFailure(f"Brak połączenia z {base_url}{path}: {error}") from error


def health_problems(body: Any) -> list[str]:
    """Sprawdza kontrakt odpowiedzi /healthz."""
    if not isinstance(body, dict):
        return ["/healthz nie zwrócił obiektu JSON"]
    problems = []
    if body.get("status") != "ok":
        problems.append(f"status = {body.get('status')!r}, oczekiwano 'ok'")
    if not isinstance(body.get("model_version"), str) or not body.get("model_version"):
        problems.append("brak model_version")
    if body.get("persistence") not in ("sql", "disabled"):
        problems.append(f"persistence = {body.get('persistence')!r}, oczekiwano sql albo disabled")
    return problems


def predict_problems(body: Any, model_version: str) -> list[str]:
    """Sprawdza kontrakt odpowiedzi /predict."""
    if not isinstance(body, dict):
        return ["/predict nie zwrócił obiektu JSON"]
    problems = []
    if set(body) != {"label", "probability", "model_version"}:
        problems.append(f"pola odpowiedzi: {sorted(body)}")
    label = body.get("label")
    if isinstance(label, bool) or label not in (0, 1):
        problems.append(f"label = {label!r}, oczekiwano 0 albo 1")
    probability = body.get("probability")
    is_number = isinstance(probability, int | float) and not isinstance(probability, bool)
    if not is_number or not 0 <= probability <= 1:
        problems.append(f"probability = {probability!r}, oczekiwano liczby z zakresu 0-1")
    if body.get("model_version") != model_version:
        problems.append("model_version z /predict różni się od /healthz")
    return problems


def count_records(container: str) -> int:
    """Liczba rekordów predykcji widziana z wnętrza kontenera usługi."""
    try:
        result = subprocess.run(
            ["docker", "exec", container, "python", "-c", COUNT_CODE],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return int(result.stdout.strip().splitlines()[-1])
    except FileNotFoundError as error:
        raise SmokeFailure("Nie znaleziono polecenia docker.") from error
    except (subprocess.SubprocessError, ValueError, IndexError) as error:
        detail = getattr(error, "stderr", "") or str(error)
        raise SmokeFailure(f"Nie udało się policzyć rekordów w {container}: {detail}") from error


def run_smoke(base_url: str, api_key: str, container: str | None) -> list[str]:
    """Wykonuje wszystkie kroki; zwraca linie raportu albo zgłasza SmokeFailure."""
    report = []

    status, health = call(base_url, "/healthz")
    problems = health_problems(health) if status == 200 else [f"kod HTTP {status}"]
    if problems:
        raise SmokeFailure("/healthz: " + "; ".join(problems))
    mode = health["persistence"]
    report.append(f"/healthz: ok | model {health['model_version']} | persistence {mode}")

    status, _ = call(base_url, "/predict", payload=SMOKE_PAYLOAD)
    if status != 401:
        raise SmokeFailure(f"/predict bez tokenu: kod HTTP {status}, oczekiwano 401")
    report.append("/predict bez tokenu: 401")

    if mode == "sql" and container is None:
        raise SmokeFailure("Tryb sql: podaj --container, żeby sprawdzić zapis rekordu.")
    before = count_records(container) if mode == "sql" else None

    status, prediction = call(base_url, "/predict", payload=SMOKE_PAYLOAD, api_key=api_key)
    if status != 200:
        raise SmokeFailure(f"/predict z tokenem: kod HTTP {status}, odpowiedź: {prediction}")
    problems = predict_problems(prediction, health["model_version"])
    if problems:
        raise SmokeFailure("/predict: " + "; ".join(problems))
    report.append(
        f"/predict z tokenem: 200 | label {prediction['label']} "
        f"| probability {prediction['probability']:.6f}"
    )

    if before is None:
        report.append("zapis: tryb disabled, brak wymogu zapisu")
    else:
        after = count_records(container)
        if after != before + 1:
            raise SmokeFailure(f"zapis: liczba rekordów {before} -> {after}, oczekiwano +1")
        report.append(f"zapis: rekord zapisany ({before} -> {after})")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wspólny smoke test API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="adres usługi")
    parser.add_argument("--container", help="kontener usługi; wymagany w trybie sql")
    args = parser.parse_args(argv)

    api_key = os.environ.get("API_KEY")
    if not api_key:
        print("SMOKE API: BŁĄD\nUstaw zmienną środowiskową API_KEY.", file=sys.stderr)
        return 1

    try:
        report = run_smoke(args.base_url, api_key, args.container)
    except SmokeFailure as error:
        print(f"SMOKE API: BŁĄD\n{error}", file=sys.stderr)
        return 1

    print("\n".join(report))
    print("SMOKE API: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
