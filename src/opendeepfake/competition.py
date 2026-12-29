"""Competition adapter: organizer manifest -> deterministic predictions
-> configurable CSV/JSON submission + reproducibility manifest.
The detector itself is unchanged; only the I/O schema is adapted."""
from __future__ import annotations
import csv, hashlib, json, platform, sys, time
from pathlib import Path
from .common import VERSION
from .service import analyze

def load_manifest(path):
    p=Path(path)
    if p.suffix.lower()==".json":
        data=json.loads(p.read_text())
        rows=data["samples"] if isinstance(data,dict) else data
    else:
        with open(p,newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    out=[]
    for i,r in enumerate(rows):
        if "path" not in r and "file" not in r:
            raise ValueError(f"manifest row {i} missing path/file")
        out.append({"id":str(r.get("id",i)),"path":str(r.get("path") or r.get("file")),
                    "label":r.get("label")})
    return out

def predict_manifest(manifest,base_dir=None,fps=1.0):
    rows=load_manifest(manifest); base=Path(base_dir or Path(manifest).parent)
    preds=[]
    for r in rows:
        p=Path(r["path"]);  p=p if p.is_absolute() else base/p
        try:
            rep=analyze(p,fps=fps); d=rep.to_dict()
            preds.append({"id":r["id"],"path":r["path"],"score":d["fusion"]["score"],
                          "assessment":d["overall_assessment"],"analysis_id":d["analysis_id"],
                          "file_hash":d["file_hash"],"error":None})
        except Exception as e:  # per-sample failure never aborts the run
            preds.append({"id":r["id"],"path":r["path"],"score":None,
                          "assessment":"INSUFFICIENT_EVIDENCE","analysis_id":None,
                          "file_hash":None,"error":type(e).__name__})
    return preds

def export_predictions(preds,out_path,fmt=None,columns=("id","score","assessment")):
    out=Path(out_path); fmt=(fmt or out.suffix.lstrip(".")).lower()
    if fmt=="json":
        out.write_text(json.dumps([{c:p.get(c) for c in columns} for p in preds],indent=2))
    elif fmt=="csv":
        with open(out,"w",newline="",encoding="utf-8") as f:
            wtr=csv.DictWriter(f,fieldnames=list(columns)); wtr.writeheader()
            for p in preds: wtr.writerow({c:p.get(c) for c in columns})
    else: raise ValueError("format must be csv or json")
    return str(out)

def reproducibility_manifest(preds,manifest_path,config=None):
    return {"platform":"OpenDeepfake-Forensics","version":VERSION,
      "created_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
      "python":sys.version.split()[0],"os":platform.system(),
      "manifest_sha256":hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
      "samples":len(preds),"errors":sum(1 for p in preds if p["error"]),
      "config":config or {},"deterministic":True,
      "note":"Scores are diagnostic evidence indicators unless a validated trained "
             "checkpoint was configured; see MODEL_CARD.md."}
