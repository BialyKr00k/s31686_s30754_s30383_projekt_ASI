# ADR-3: Jak model trafia do usługi i obrazu

- **Status:** proponowany (szkic S4; uzupełnienie w S5, finalizacja w S6)
- **Sprint:** S4
- **Autor:** Michał Sebastianowicz
- **Recenzent:** Bartosz Wołosz

## Kontekst

API ze Sprintu 4 wczytuje model raz, przy starcie, funkcją `load_model_package` z katalogu
wskazanego przez `MODEL_DIR`. Model produkcyjny (ADR-2) to pakiet `ag_gbm`: katalog z modelem
AutoGluon i plikiem `metadata.json`, opublikowany w W&B jako artefakt `iranian-churn-model`
z aliasem `production`.

Katalog `data/` nie jest w repozytorium, więc samo sklonowanie repo nie daje modelu. Musimy
ustalić, skąd usługa w kontenerze bierze pakiet modelu. Ograniczenia:

- usługa ma startować bez treningu i bez dostępu do W&B (smoke API nie pobiera niczego z W&B),
- w obrazie nie może być sekretów ani adresów,
- wersje bibliotek modelu w obrazie muszą być zgodne z `library_versions` w `metadata.json`,
- ten sam obraz ma docelowo działać w Cloud Run (S6).

## Rozważone opcje

1. **Model wbudowany w obraz przy budowaniu.** Przed `docker build` pobieramy pakiet
   `production` z W&B do `data/06_models/packages/ag_gbm`, a Dockerfile kopiuje go do `/app/model`.
2. **Pobieranie modelu z W&B przy starcie usługi.** Obraz zawiera tylko kod; kontener przy
   starcie loguje się do W&B i ściąga artefakt.
3. **Model na wolumenie.** Obraz zawiera tylko kod; katalog z modelem podłączamy przez `-v`
   przy `docker run`.

## Decyzja

Wybieramy opcję 1: pakiet modelu jest częścią obrazu. Obraz jest wtedy kompletny i powtarzalny:
ten sam tag obrazu to zawsze ten sam kod, te same biblioteki i ten sam model. Usługa nie
potrzebuje klucza W&B ani sieci, żeby wystartować.

Liczby z naszego systemu (pomiar lokalny, obraz `asi-api:s4`, 22.12.2026):

| Wielkość | Wartość | Skąd pochodzi |
|---|---|---|
| Rozmiar pakietu modelu | 2,5 MB (15 plików) | artefakt `iranian-churn-model:production` w W&B |
| Kontekst budowania obrazu | 2,39 MB | `docker build` (`transferring context`) |
| Rozmiar obrazu | 1,21 GB na dysku, 272 MB skompresowany | `docker images asi-api` |
| Pamięć usługi z wczytanym modelem | 177 MiB | `docker stats` po predykcji |
| Limit 512 MB | usługa działa (34,6% limitu) | `docker run --memory 512m` + smoke API |
| Limit 128 MB | kontener zabity przy starcie (`OOMKilled`, kod 137) | `docker run --memory 128m` |
| Zgodność wyniku | identyczne prawdopodobieństwo dla tego samego wiersza na macOS i w kontenerze Linux | `/predict` przed i po konteneryzacji |

Model waży 2,5 MB przy obrazie 1,21 GB, więc wbudowanie go praktycznie nie zmienia rozmiaru
obrazu. O rozmiarze decydują biblioteki (AutoGluon z zależnościami), nie model.

Szczegóły realizacji:

- `requirements/api.txt` zawiera tylko biblioteki potrzebne usłudze, w wersjach zgodnych
  z `metadata.json` (autogluon.tabular 1.6.3, pandas 2.3.3, scikit-learn 1.7.2, joblib 1.6.0);
  bez Kedro, W&B i CatBoosta.
- `.dockerignore` działa jako lista dozwolonych plików; do obrazu nie trafia `.env`, dane ani
  `.git`. Wycinamy też `model/utils/data` (kopia danych treningowych AutoGluona), bo nie jest
  potrzebna do predykcji.
- `MODEL_DIR=/app/model` jest ustawione w obrazie. `API_KEY`, `PERSISTENCE_MODE`
  i `DATABASE_URL` podajemy dopiero przy uruchomieniu.
- Baza SQLite leży na wolumenie (`/var/lib/asi`), poza obrazem; usługa działa jako użytkownik
  bez uprawnień roota.

## Odrzucone alternatywy

- **Pobieranie z W&B przy starcie:** usługa potrzebowałaby klucza W&B (dodatkowy sekret),
  biblioteki `wandb` w obrazie i dostępu do sieci przy każdym starcie. Awaria W&B oznaczałaby
  brak startu usługi, a start trwałby dłużej. Przy modelu 2,5 MB nie zyskujemy nic w zamian.
- **Model na wolumenie:** lokalnie działa, ale obraz przestaje być kompletny (ten sam obraz
  może działać z różnymi modelami), a w Cloud Run nie mamy prostego lokalnego wolumenu.

## Konsekwencje

- Zmiana modelu oznacza zbudowanie nowego obrazu. Wersję modelu widać w `/healthz`
  (`model_version`, obecnie `ag_gbm-846acde`).
- Do zbudowania obrazu potrzebny jest lokalnie pobrany pakiet `production`; samo repo nie
  wystarczy. Dlatego obrazu nie budujemy w CI (CI testuje API na lekkim modelu testowym).
- Obraz zbudowany na Macu z Apple Silicon ma architekturę `arm64`. Na potrzeby Cloud Run
  trzeba go zbudować jako `linux/amd64` (pre-flight w S5, wdrożenie w S6).
- Limit pamięci dla usługi: 512 MB wystarcza z zapasem; 128 MB to za mało.
- Do uzupełnienia w S5: stan i konfiguracja w systemie wielousługowym (Postgres w compose).
- Do uzupełnienia w S6: sekrety (`API_KEY` z Secret Managera), tryb `disabled` w Cloud Run,
  sposób wdrożenia.

## Historia

| Data | Zmiana |
|---|---|
| 22.12.2026 | utworzenie (szkic S4: jak model trafia do usługi i obrazu) |
