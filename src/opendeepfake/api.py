"""REST API - FastAPI is the single supported implementation.

No second hand-written HTTP server: authentication, authorization
(job/report ownership), rate limiting and upload handling exist in
exactly one place. Install with: pip install -e .[api]
Auth: when ODF_API_KEY is set, every endpoint except /health requires
X-API-Key; jobs/reports are owned by the key hash and other owners get
404 (no existence leak). Jobs persist in SQLite (jobs.JobStore) with a
bounded queue and bounded worker concurrency.
"""
from __future__ import annotations
import os, tempfile, threading, time
from collections import defaultdict, deque
from pathlib import Path
from .common import VERSION, new_id
from .service import analyze
from .registry import list_models, get_model
from .security import sanitize_filename, media_type_for, ValidationError, MAX_BYTES
from .jobs import JobStore, owner_id

_store=None; _sem=None; _rate=defaultdict(deque); _rate_lock=threading.Lock()

def store():
    global _store,_sem
    if _store is None:
        _store=JobStore()
        _sem=threading.BoundedSemaphore(int(os.environ.get("ODF_MAX_WORKERS",2)))
    return _store

def health():
    return {"status":"ok","version":VERSION,"service":"opendeepfake-forensics"}

def _rate_ok(owner):
    limit=int(os.environ.get("ODF_RATE_LIMIT_PER_MIN",60)); now=time.time()
    with _rate_lock:
        q=_rate[owner]
        while q and q[0]<now-60: q.popleft()
        if len(q)>=limit: return False
        q.append(now); return True

def _run_job(job_id,path):
    with _sem:
        store().update(job_id,"running")
        try:
            report=analyze(path)
            store().update(job_id,"completed",analysis_id=report.analysis_id,
                           report=report.to_dict())
        except Exception as e:
            store().update(job_id,"failed",error=type(e).__name__)
        finally:
            Path(path).unlink(missing_ok=True)
            try: Path(path).parent.rmdir()
            except OSError: pass

def submit(filename,data:bytes,api_key=None):
    if len(data)>MAX_BYTES: raise ValidationError("file too large")
    name=sanitize_filename(filename)
    tmp=Path(tempfile.mkdtemp(prefix="odf-api-"))/name
    tmp.write_bytes(data)
    job_id=new_id("job")
    try:
        store().create(job_id,owner_id(api_key))
    except Exception:
        tmp.unlink(missing_ok=True)
        try: tmp.parent.rmdir()
        except OSError: pass
        raise
    threading.Thread(target=_run_job,args=(job_id,str(tmp)),daemon=True).start()
    return job_id

def serve(host="127.0.0.1",port=8000):
    try:
        import uvicorn
    except ImportError as e:
        raise RuntimeError("FastAPI stack not installed: pip install -e .[api]") from e
    if app is None:
        raise RuntimeError("FastAPI stack not installed: pip install -e .[api]")
    uvicorn.run(app,host=host,port=port)

try:
    from fastapi import FastAPI, UploadFile, HTTPException, Header, Request
    from fastapi.responses import JSONResponse, Response
    from pydantic import BaseModel

    app=FastAPI(title="OpenDeepfake Forensics",version=VERSION)

    def _auth(x_api_key):
        key=os.environ.get("ODF_API_KEY")
        if key and x_api_key!=key: raise HTTPException(401,"unauthorized")
        owner=owner_id(x_api_key)
        if not _rate_ok(owner): raise HTTPException(429,"rate limit exceeded")
        return owner

    class EvaluateRequest(BaseModel):
        scores: list[float]; labels: list[int]; threshold: float=0.5

    @app.exception_handler(Exception)
    async def _unhandled(request:Request,exc:Exception):
        return JSONResponse(status_code=500,content={"error":"internal error"})

    @app.get("/api/v1/health")
    def _health(): return health()

    @app.get("/api/v1/models")
    def _models(x_api_key:str|None=Header(default=None)):
        _auth(x_api_key); return {"models":list_models()}

    @app.get("/api/v1/models/{model_id}")
    def _model(model_id:str,x_api_key:str|None=Header(default=None)):
        _auth(x_api_key); m=get_model(model_id)
        if m is None: raise HTTPException(404,"model not found")
        return m

    @app.get("/api/v1/system/status")
    def _status(x_api_key:str|None=Header(default=None)):
        _auth(x_api_key)
        return {"version":VERSION,"jobs":store().counts(),
                "max_pending":store().max_pending,
                "auth_required":bool(os.environ.get("ODF_API_KEY"))}

    @app.get("/api/v1/hardware")
    def _hardware(x_api_key:str|None=Header(default=None)):
        _auth(x_api_key)
        from .hardware import discover,suggest_batch
        return {"hardware":discover(),"suggestion":suggest_batch()}
    @app.get("/api/v1/providers")
    def _providers(x_api_key:str|None=Header(default=None)):
        _auth(x_api_key)
        from .providers import provider_status
        return provider_status()
    @app.get("/api/v1/benchmarks")
    def _benchmarks(x_api_key:str|None=Header(default=None)):
        _auth(x_api_key)
        return {"benchmarks":[],"note":"Benchmark scope is limited to the subsampled "
                "audio evaluation documented in docs/competition/BENCHMARK_RESULTS.md; "
                "no image/video or full official-eval accuracy is claimed. Synthetic "
                "fusion fixture metrics are not detection accuracy."}

    @app.post("/api/v1/evaluate")
    def _evaluate(req:EvaluateRequest,x_api_key:str|None=Header(default=None)):
        _auth(x_api_key)
        if len(req.scores)!=len(req.labels) or not req.scores:
            raise HTTPException(400,"scores and labels must be non-empty and equal length")
        from .evaluation import metrics, bootstrap_ci
        result=metrics(req.scores,req.labels,req.threshold)
        result["roc_auc_ci"]=bootstrap_ci(req.scores,req.labels)
        return result

    async def _analyze_impl(file,kind,x_api_key):
        _auth(x_api_key)
        # bounded streaming read: never unbounded into memory
        chunks=[]; total=0
        while True:
            chunk=await file.read(1<<20)
            if not chunk: break
            total+=len(chunk)
            if total>MAX_BYTES: raise HTTPException(413,"file too large")
            chunks.append(chunk)
        data=b"".join(chunks)
        detected=media_type_for(file.filename or "",data)
        if detected is None:
            raise HTTPException(400,"unsupported, empty or extension/magic-mismatched file")
        if kind!="media" and detected!=kind:
            raise HTTPException(400,f"expected {kind} file, got {detected}; "
                                f"use /api/v1/analyze/{detected} or /api/v1/analyze")
        try:
            job_id=submit(file.filename or "upload.bin",data,api_key=x_api_key)
        except ValidationError as e: raise HTTPException(400,str(e))
        except RuntimeError: raise HTTPException(503,"job queue full; retry later")
        return {"job_id":job_id,"status":"queued","kind":kind}

    @app.post("/api/v1/analyze",status_code=202)
    async def _analyze(file:UploadFile,x_api_key:str|None=Header(default=None)):
        return await _analyze_impl(file,"media",x_api_key)
    @app.post("/api/v1/analyze/image",status_code=202)
    async def _analyze_image(file:UploadFile,x_api_key:str|None=Header(default=None)):
        return await _analyze_impl(file,"image",x_api_key)
    @app.post("/api/v1/analyze/video",status_code=202)
    async def _analyze_video(file:UploadFile,x_api_key:str|None=Header(default=None)):
        return await _analyze_impl(file,"video",x_api_key)
    @app.post("/api/v1/analyze/audio",status_code=202)
    async def _analyze_audio(file:UploadFile,x_api_key:str|None=Header(default=None)):
        return await _analyze_impl(file,"audio",x_api_key)

    @app.get("/api/v1/jobs")
    def _jobs(limit:int=50,offset:int=0,x_api_key:str|None=Header(default=None)):
        owner=_auth(x_api_key)
        return {"jobs":store().list(owner=owner,limit=min(limit,200),offset=offset)}

    @app.get("/api/v1/jobs/{job_id}")
    def _job(job_id:str,x_api_key:str|None=Header(default=None)):
        owner=_auth(x_api_key); job=store().get(job_id,owner=owner)
        if job is None: raise HTTPException(404,"job not found")
        return job

    @app.delete("/api/v1/jobs/{job_id}")
    def _delete(job_id:str,x_api_key:str|None=Header(default=None)):
        owner=_auth(x_api_key)
        if not store().delete(job_id,owner=owner):
            raise HTTPException(404,"job not found")
        return {"deleted":True}

    @app.get("/api/v1/reports/{analysis_id}")
    def _report(analysis_id:str,x_api_key:str|None=Header(default=None)):
        owner=_auth(x_api_key); rep=store().get_report(analysis_id,owner=owner)
        if rep is None: raise HTTPException(404,"report not found")
        return rep

    @app.get("/api/v1/reports/{analysis_id}/download")
    def _download(analysis_id:str,format:str="json",
                  x_api_key:str|None=Header(default=None)):
        owner=_auth(x_api_key); rep=store().get_report(analysis_id,owner=owner)
        if rep is None: raise HTTPException(404,"report not found")
        if format=="pdf":
            from .reporting import write_pdf
            with tempfile.TemporaryDirectory() as td:
                pdf=Path(td)/"report.pdf"; write_pdf(rep,pdf)
                return Response(pdf.read_bytes(),media_type="application/pdf")
        import json as _json
        return Response(_json.dumps(rep,indent=2),media_type="application/json")
except ImportError:
    app=None
