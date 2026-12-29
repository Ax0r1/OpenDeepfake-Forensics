"""Persistent, bounded job store (SQLite). Replaces unbounded in-memory
dicts: jobs/reports survive restart, concurrency and queue are capped,
retention is enforced, and every job has an owner (API-key hash)."""
from __future__ import annotations
import hashlib, json, os, sqlite3, threading, time

def owner_id(api_key):
    return hashlib.sha256((api_key or "local-anonymous").encode()).hexdigest()[:16]

class JobStore:
    def __init__(self,db_path=None,max_pending=None,retention_hours=None):
        self.db_path=str(db_path or os.environ.get("ODF_DB_PATH","opendeepfake.db"))
        self.max_pending=int(max_pending or os.environ.get("ODF_MAX_PENDING_JOBS",32))
        self.retention_hours=float(retention_hours or os.environ.get("ODF_RETENTION_HOURS",168))
        self._lock=threading.Lock()
        self._init()
    def _conn(self):
        parent=os.path.dirname(os.path.abspath(self.db_path)); os.makedirs(parent,exist_ok=True)
        c=sqlite3.connect(self.db_path,timeout=10); c.row_factory=sqlite3.Row; return c
    def _init(self):
        with self._lock,self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS jobs(
              job_id TEXT PRIMARY KEY, owner TEXT, status TEXT, analysis_id TEXT,
              report TEXT, error TEXT, created REAL, updated REAL)""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_jobs_owner ON jobs(owner,created)")
    def prune(self):
        cutoff=time.time()-self.retention_hours*3600
        with self._lock,self._conn() as c:
            c.execute("DELETE FROM jobs WHERE created<? AND status IN ('completed','failed','cancelled')",(cutoff,))
    def create(self,job_id,owner):
        self._init(); self.prune()
        with self._lock,self._conn() as c:
            n=c.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            if n>=self.max_pending: raise RuntimeError("job queue full; retry later")
            now=time.time()
            c.execute("INSERT INTO jobs VALUES (?,?, 'queued',NULL,NULL,NULL,?,?)",(job_id,owner,now,now))
    def update(self,job_id,status,analysis_id=None,report=None,error=None):
        with self._lock,self._conn() as c:
            c.execute("UPDATE jobs SET status=?,analysis_id=?,report=?,error=?,updated=? WHERE job_id=?",
                      (status,analysis_id,json.dumps(report) if report is not None else None,error,time.time(),job_id))
    def get(self,job_id,owner=None):
        with self._conn() as c:
            row=c.execute("SELECT * FROM jobs WHERE job_id=?",(job_id,)).fetchone()
        if row is None: return None
        d=dict(row)
        if owner is not None and d["owner"]!=owner: return None  # no existence leak
        if d.get("report"): d["report"]=json.loads(d["report"])
        return d
    def get_report(self,analysis_id,owner=None):
        with self._conn() as c:
            row=c.execute("SELECT * FROM jobs WHERE analysis_id=?",(analysis_id,)).fetchone()
        if row is None: return None
        d=dict(row)
        if owner is not None and d["owner"]!=owner: return None
        return json.loads(d["report"]) if d.get("report") else None
    def delete(self,job_id,owner=None):
        job=self.get(job_id,owner)
        if job is None: return False
        with self._lock,self._conn() as c:
            c.execute("DELETE FROM jobs WHERE job_id=?",(job_id,))
        return True
    def list(self,owner=None,limit=50,offset=0):
        q="SELECT job_id,owner,status,analysis_id,created,updated FROM jobs"
        args=[]
        if owner is not None: q+=" WHERE owner=?"; args.append(owner)
        q+=" ORDER BY created DESC LIMIT ? OFFSET ?"; args+=[int(limit),int(offset)]
        with self._conn() as c:
            return [dict(r) for r in c.execute(q,args)]
    def counts(self):
        with self._conn() as c:
            rows=c.execute("SELECT status,COUNT(*) n FROM jobs GROUP BY status").fetchall()
        return {r["status"]:r["n"] for r in rows}
