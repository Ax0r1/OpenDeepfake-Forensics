"""REST API. FastAPI app when FastAPI is installed; identical routes on a
stdlib HTTP server otherwise, so local execution never depends on a
heavy stack. Auth: set ODF_API_KEY to require X-API-Key on hosted deploys."""
from __future__ import annotations
import json, os, tempfile, threading
from pathlib import Path
from .common import VERSION, new_id
from .service import analyze
from .registry import list_models
from .security import sanitize_filename, ValidationError, MAX_BYTES

JOBS = {}
REPORTS = {}
_LOCK = threading.Lock()

def _run_job(job_id, path):
    try:
        report = analyze(path)
        with _LOCK:
            REPORTS[report.analysis_id] = report.to_dict()
            JOBS[job_id] = {"job_id": job_id, "status": "completed",
                            "analysis_id": report.analysis_id, "report": report.to_dict()}
    except Exception as e:
        with _LOCK:
            JOBS[job_id] = {"job_id": job_id, "status": "failed", "error": str(e)}
    finally:
        Path(path).unlink(missing_ok=True)

def submit(filename, data: bytes):
    if len(data) > MAX_BYTES:
        raise ValidationError("file too large")
    name = sanitize_filename(filename)
    tmp = Path(tempfile.mkdtemp(prefix="odf-api-")) / name
    tmp.write_bytes(data)
    job_id = new_id("job")
    with _LOCK:
        JOBS[job_id] = {"job_id": job_id, "status": "running"}
    threading.Thread(target=_run_job, args=(job_id, str(tmp)), daemon=True).start()
    return job_id

def health():
    return {"status": "ok", "version": VERSION, "service": "opendeepfake-forensics"}

def _authorized(headers):
    key = os.environ.get("ODF_API_KEY")
    return not key or headers.get("x-api-key") == key

# ---- stdlib server (always available) ----
def serve(host="127.0.0.1", port=8000):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass
        def _json(self, code, payload):
            body = json.dumps(payload, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if not _authorized({k.lower(): v for k, v in self.headers.items()}):
                return self._json(401, {"error": "unauthorized"})
            if self.path == "/api/v1/health":
                return self._json(200, health())
            if self.path == "/api/v1/models":
                return self._json(200, {"models": list_models()})
            if self.path.startswith("/api/v1/jobs/"):
                job = JOBS.get(self.path.rsplit("/", 1)[-1])
                return self._json(200 if job else 404, job or {"error": "job not found"})
            if self.path.startswith("/api/v1/reports/"):
                rep = REPORTS.get(self.path.rsplit("/", 1)[-1])
                return self._json(200 if rep else 404, rep or {"error": "report not found"})
            return self._json(404, {"error": "not found"})
        def do_DELETE(self):
            job_id = self.path.rsplit("/", 1)[-1]
            with _LOCK:
                existed = JOBS.pop(job_id, None)
            return self._json(200 if existed else 404, {"deleted": bool(existed)})
        def do_POST(self):
            if not _authorized({k.lower(): v for k, v in self.headers.items()}):
                return self._json(401, {"error": "unauthorized"})
            if not self.path.startswith("/api/v1/analyze"):
                return self._json(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BYTES + 1024 * 1024:
                return self._json(413, {"error": "file too large"})
            body = self.rfile.read(length)
            filename, data = _parse_multipart(self.headers.get("Content-Type", ""), body)
            if data is None:
                return self._json(400, {"error": "multipart file field required"})
            try:
                job_id = submit(filename, data)
            except ValidationError as e:
                return self._json(400, {"error": str(e)})
            return self._json(202, {"job_id": job_id, "status": "running"})
    ThreadingHTTPServer((host, port), H).serve_forever()

def _parse_multipart(content_type, body):
    if "multipart/form-data" not in content_type:
        return None, None
    boundary = content_type.split("boundary=")[-1].strip().strip('"').encode()
    for part in body.split(b"--" + boundary):
        if b'filename="' in part:
            head, _, data = part.partition(b"\r\n\r\n")
            name = head.split(b'filename="')[1].split(b'"')[0].decode(errors="ignore")
            return name, data.rstrip(b"\r\n-")
    return None, None

# ---- FastAPI app (when installed) ----
try:
    from fastapi import FastAPI, UploadFile, HTTPException, Header
    app = FastAPI(title="OpenDeepfake Forensics", version=VERSION)

    @app.get("/api/v1/health")
    def _health():
        return health()

    @app.get("/api/v1/models")
    def _models():
        return {"models": list_models()}

    @app.post("/api/v1/analyze", status_code=202)
    @app.post("/api/v1/analyze/image", status_code=202)
    @app.post("/api/v1/analyze/video", status_code=202)
    @app.post("/api/v1/analyze/audio", status_code=202)
    async def _analyze(file: UploadFile, x_api_key: str | None = Header(default=None)):
        if not _authorized({"x-api-key": x_api_key}):
            raise HTTPException(401, "unauthorized")
        data = await file.read()
        try:
            job_id = submit(file.filename or "upload.bin", data)
        except ValidationError as e:
            raise HTTPException(400, str(e))
        return {"job_id": job_id, "status": "running"}

    @app.get("/api/v1/jobs/{job_id}")
    def _job(job_id: str):
        if job_id not in JOBS:
            raise HTTPException(404, "job not found")
        return JOBS[job_id]

    @app.delete("/api/v1/jobs/{job_id}")
    def _delete(job_id: str):
        return {"deleted": JOBS.pop(job_id, None) is not None}

    @app.get("/api/v1/reports/{analysis_id}")
    def _report(analysis_id: str):
        if analysis_id not in REPORTS:
            raise HTTPException(404, "report not found")
        return REPORTS[analysis_id]
except ImportError:
    app = None
