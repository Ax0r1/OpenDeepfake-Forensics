# Deployment

Local: `pip install -e .[api,dashboard]`, then `opendeepfake serve` or
`streamlit run app/dashboard/app.py`. Docker: `docker compose up api`
(dashboard: `docker compose --profile dashboard up`).

Jobs persist in SQLite (`ODF_DB_PATH`), bounded by `ODF_MAX_PENDING_JOBS`,
`ODF_MAX_WORKERS`, `ODF_RATE_LIMIT_PER_MIN`, `ODF_RETENTION_HOURS`.
Set `ODF_API_KEY` for hosted deployments; every endpoint except health
then requires `X-API-Key` and jobs/reports are owner-scoped.
PostgreSQL/Celery/Redis/S3 are documented scale-out options, not bundled;
the SQLite store is the supported single-node deployment.
GPU: adapters auto-select CUDA when PyTorch + checkpoint are supplied;
GPU execution was not tested in the build environment (no GPU).
