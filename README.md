# ModelWatch

Real-time ML model monitoring: a served classifier instrumented with
prediction logging, statistical drift detection (PSI), and a live dashboard
with threshold-based alerting — structured as a production-style Python
service rather than a single script.

## Architecture

```
Traffic (script or real clients)
        |
        v
Model serving API (FastAPI) --logs--> Postgres/SQLite (predictions table)
        |                                        ^
        v                                        |
   ml/registry.py                         drift-check job (scheduled)
   (cached model load)                     reads predictions, computes PSI,
                                            writes drift_scores, alerts Slack
                                                        |
                                                        v
                                              Dashboard (Streamlit)
                                              reads predictions + drift_scores
```

**Layers, and why they're separated this way:**
- `db/models.py` + `db/session.py` — ORM models and engine/session management.
  Swapping SQLite for Postgres is a one-line env var change (`DATABASE_URL`),
  not a code change.
- `db/repository.py` — every read/write to the database goes through here.
  Routes, the drift job, and the dashboard call repository functions, never
  raw SQLAlchemy queries. This is what makes `tests/test_repository.py`
  possible without spinning up a real API.
- `ml/drift.py` — the drift math, deliberately independent of the DB and API
  so it's testable as pure functions (`tests/test_drift.py`).
- `ml/registry.py` — loads model artifacts once (cached), instead of every
  request re-reading a pickle file from disk.
- `api/` — FastAPI app split into `schemas` (request/response validation),
  `deps` (dependency providers, overridable in tests), `routes` (endpoints),
  and `main` (app factory + centralized exception handling).
- `jobs/drift_check.py` — a standalone entrypoint meant to run on a schedule,
  not inside the API process. In production this would be a k8s CronJob;
  docker-compose here just loops it in a sidecar container.

## Local development (no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

python -m modelwatch.ml.train      # trains model, writes artifacts/
pytest -v                          # run the test suite
```

Then, three terminals:

```bash
make api          # uvicorn on :8000
make traffic       # replays test data, injects drift after 150 requests
make dashboard     # streamlit on :8501
```

Once 100+ requests are logged, check for drift:

```bash
make drift
```

You should see something like:
```
Drift alert: 1 feature(s) over threshold: {'mean radius': 2.46}
```

## Running with Docker (Postgres instead of SQLite)

```bash
python -m modelwatch.ml.train   # artifacts/ must exist before building images
docker compose up --build
```

This starts Postgres, the API (`:8000`), the dashboard (`:8501`), and a
drift-check sidecar that runs every 60 seconds. All three app containers
share the same Postgres instance via `DATABASE_URL`.

## Testing

```bash
pytest -v          # 14 tests: drift math, repository, API contract
ruff check src tests
```

- `test_drift.py` — verifies PSI is near-zero for identical distributions,
  correctly flags large and mild shifts, and that `compute_drift_report`
  isolates which specific feature drifted (not just "something changed").
- `test_repository.py` — round-trips predictions and drift scores through an
  in-memory SQLite DB.
- `test_api.py` — hits `/health` and `/predict` through FastAPI's
  `TestClient` with a fake model and fake DB injected via dependency
  overrides, so tests don't depend on trained artifacts existing.

## Known limitations (worth being able to explain)

- **PSI is noisy on small samples and skewed features.** This dataset's
  `area error` feature has heavy outliers; at realistic sample sizes it threw
  false positives with 10 bins. Fixed by dropping to 5 bins and requiring
  100+ samples before alerting — see the tuning note at the top of
  `ml/drift.py`.
- **PSI only detects input drift, not concept drift.** It can't tell you the
  model's accuracy dropped — only that the input distribution changed.
  Catching real accuracy degradation needs ground-truth labels arriving
  later via a feedback loop, which isn't built here.
- **No Alembic migrations.** `db/session.py` uses `create_all()` for
  simplicity. A real production system would version schema changes with
  Alembic instead.
- **The drift job is a polling loop in Docker, not a real scheduler.** Fine
  for a demo; production would use a k8s CronJob or a proper task queue.

## Possible extensions

- Add Alembic migrations
- Add a second drift metric (KS-test) and compare sensitivity to PSI
- Add ground-truth label ingestion to track real accuracy over time
- Move prediction logging off the request path onto a queue (Celery/RQ)
- Add request-level auth / rate limiting to the API
