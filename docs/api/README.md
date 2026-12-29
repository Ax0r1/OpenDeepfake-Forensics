# API Reference
POST /api/v1/analyze[/image|/video|/audio] (multipart file) -> 202 {job_id}
GET /api/v1/jobs/{id} | DELETE /api/v1/jobs/{id}
GET /api/v1/reports/{analysis_id} | GET /api/v1/models | GET /api/v1/health
FastAPI provides OpenAPI docs at /docs when installed; the stdlib server
implements identical routes. Set ODF_API_KEY to require X-API-Key.
