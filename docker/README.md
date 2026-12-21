# docker/ — obrazy kontenerów

> Scaffold do rozwijania w Sprintach 4 i 5. Dockerfile i Compose piszą zespoły.

| Plik | Sprint | Kontrakt |
|---|---|---|
| `docker/api.Dockerfile` | S4 | obraz API bez condy; wersje bibliotek modelu jak w treningu; port z `$PORT`; bez sekretów i adresów w obrazie |
| `.dockerignore` (katalog główny) | S4 | do obrazu nie trafiają dane, sekrety ani lokalne artefakty |
| `.env.example` (katalog główny) | S4, uzupełniany w S5 | nazwy zmiennych bez prawdziwych wartości |
| `docker/ui.Dockerfile` | S5 | obraz UI bez zależności ML |
| `docker-compose.yml` (katalog główny) | S5 | usługi `api`, `ui` i `db` (Postgres z nazwanym wolumenem), konfiguracja z `.env`, healthchecki |

Na potrzeby Cloud Run obraz API budujemy jako `linux/amd64` (pre-flight w S5, wdrożenie w S6).

## Sprint 4 — lokalna weryfikacja kontenera API

Po przygotowaniu `docker/api.Dockerfile` można zbudować obraz poleceniem:

```bash
docker build -f docker/api.Dockerfile -t asi-api:s4 .
```

Następnie zespół uruchamia kontener z `PORT`, konfiguracją `API_KEY`, trybem `sql`
i **wolumenem na bazę SQLite**. Ścieżka wolumenu i zmienna `DATABASE_URL` muszą
odpowiadać zaimplementowanej konfiguracji. Do obrazu nie kopiujcie `.env`,
sekretów, pełnych danych ani lokalnych artefaktów nieprzeznaczonych do wdrożenia.

Sprawdźcie wspólnym smoke testem `/healthz`, `/predict`, zapis rekordu i brak
publicznego dostępu do `/predict` bez tokenu. Powtórzcie uruchomienie z limitem
`docker run --memory ...`. Konkretny limit dobierzcie do waszego modelu i zanotujcie
wynik. **Pełny trening i pobieranie W&B nie są częścią smoke testu API.**

Obraz musi umieć wczytać wybrany model ze Sprintu 3, dlatego wersje bibliotek
modelowych muszą być zgodne z pakietem modelu; sam `preflight-s4.txt` nie wystarczy.


## Sprint 4 — jak uruchamiamy kontener API

Przed budowaniem pobierz pakiet modelu `production` z W&B (artefakt `iranian-churn-model`)
do `data/06_models/packages/ag_gbm` (uzasadnienie: ADR-3).

```bash
docker build -f docker/api.Dockerfile -t asi-api:s4 .

docker run -d --name asi-api -p 8000:8000 \
  --memory 512m --memory-swap 512m \
  -e PORT=8000 \
  -e API_KEY="$API_KEY" \
  -e PERSISTENCE_MODE=sql \
  -e DATABASE_URL=sqlite:////var/lib/asi/predictions.db \
  -v asi-api-data:/var/lib/asi \
  asi-api:s4

API_KEY="$API_KEY" python scripts/smoke_api.py --container asi-api
```

Wynik pomiaru (22.12.2026): usługa z wczytanym modelem zajmuje ok. 177 MiB; z limitem
512 MB działa i przechodzi smoke, z limitem 128 MB kontener jest zabijany przy starcie
(`OOMKilled`, kod 137). Rekordy w SQLite na wolumenie `asi-api-data` przetrwały usunięcie
i ponowne uruchomienie kontenera.
