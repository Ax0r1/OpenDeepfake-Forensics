"""Dataset adapters (manifest-based). Restricted datasets are never
redistributed; operators acquire them under each dataset's own terms and
point the adapter at a local manifest CSV: path,label,group[,identity]."""
from __future__ import annotations
import csv, hashlib, random
from collections import Counter
from pathlib import Path

DATASETS = {
 "faceforensics++": {"modality":"video","access":"request from dataset owners; research terms",
   "url":"https://github.com/ondyari/FaceForensics"},
 "dfdc": {"modality":"video","access":"Kaggle/DFDC terms","url":"https://ai.meta.com/datasets/dfdc/"},
 "celeb-df": {"modality":"video","access":"request from authors","url":"https://github.com/yuezunli/celeb-deepfakeforensics"},
 "deeperforensics-1.0": {"modality":"video","access":"request from authors","url":"https://github.com/EndlessSora/DeeperForensics-1.0"},
 "asvspoof2019": {"modality":"audio","access":"ASVspoof challenge terms","url":"https://www.asvspoof.org/"},
 "asvspoof2021": {"modality":"audio","access":"ASVspoof challenge terms","url":"https://www.asvspoof.org/"},
 "wilddeepfake": {"modality":"video","access":"request from authors","url":"https://github.com/OpenTAI/wilddeepfake"},
 "wavefake": {"modality":"audio","access":"dataset terms","url":"https://zenodo.org/records/5642694"},
 "mlaad": {"modality":"audio","access":"dataset terms","url":"https://github.com/ressl/mlaad"},
 "av-deepfake1m": {"modality":"audio_visual","access":"request from authors","url":"https://github.com/ControlNet/AV-Deepfake1M"},
 "fakeavceleb": {"modality":"audio_visual","access":"request from authors","url":"https://github.com/DASH-Lab/FakeAVCeleb"},
}

class DatasetAdapter:
    def __init__(self, name, manifest):
        if name not in DATASETS:
            raise ValueError(f"unknown dataset {name}; known: {sorted(DATASETS)}")
        self.name, self.manifest = name, Path(manifest)
        self.rows = []
    def load(self, verify_files=False):
        with open(self.manifest, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                label = int(row["label"])
                if label not in (0, 1):
                    raise ValueError(f"label must be 0/1: {row}")
                entry = {"path": row["path"], "label": label,
                         "group": row.get("group") or "",
                         "identity": row.get("identity", "")}
                if verify_files:
                    p = Path(entry["path"])
                    entry["exists"] = p.is_file()
                    entry["sha256"] = stream_sha256(p) if p.is_file() else None
                self.rows.append(entry)
        return self.rows
    def summary(self):
        labels = Counter(r["label"] for r in self.rows)
        paths = [r["path"] for r in self.rows]
        return {"dataset": self.name, "samples": len(self.rows),
                "class_distribution": dict(labels),
                "duplicate_paths": len(paths) - len(set(paths)),
                "groups": len({r["group"] for r in self.rows}),
                "access": DATASETS[self.name]}
    def split(self, seed=42, ratios=(0.7, 0.15, 0.15)):
        """Group-based split: a source group never crosses splits (leakage guard)."""
        groups = sorted({r["group"] for r in self.rows})
        random.Random(seed).shuffle(groups)
        n = len(groups)
        cuts = [int(n * ratios[0]), int(n * (ratios[0] + ratios[1]))]
        parts = [set(groups[:cuts[0]]), set(groups[cuts[0]:cuts[1]]), set(groups[cuts[1]:])]
        return tuple([r for r in self.rows if r["group"] in part] for part in parts)

def stream_sha256(path, chunk=1<<20):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for c in iter(lambda:f.read(chunk),b""): h.update(c)
    return h.hexdigest()

def _split_groups(self, seed=42, ratios=(0.7,0.15,0.15), unknown_group="fail"):
    if len(ratios)!=3 or any(r<0 for r in ratios) or abs(sum(ratios)-1.0)>1e-6:
        raise ValueError(f"split ratios must be 3 non-negative values summing to 1: {ratios}")
    # Union-find over group+identity so neither crosses splits.
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
        return x
    def union(a,b): parent[find(a)]=find(b)
    for r in self.rows:
        keys=[]
        if r.get("group"): keys.append("g:"+r["group"])
        if r.get("identity"): keys.append("i:"+r["identity"])
        if not keys:
            if unknown_group=="fail":
                raise ValueError("missing group/identity metadata: refusing path-based split as leakage-unsafe; supply group or identity, or unknown_group='singleton' explicitly")
            keys=["s:"+r["path"]]
        for k in keys[1:]: union(keys[0],k)
        r["_keys"]=keys
    for r in self.rows: r["_cluster"]=find(r["_keys"][0])
    clusters=sorted({r["_cluster"] for r in self.rows})
    random.Random(seed).shuffle(clusters)
    n=len(clusters); cuts=[int(n*ratios[0]),int(n*(ratios[0]+ratios[1]))]
    parts=[set(clusters[:cuts[0]]),set(clusters[cuts[0]:cuts[1]]),set(clusters[cuts[1]:])]
    out=tuple([{k:v for k,v in r.items() if not k.startswith("_")} for r in self.rows if r["_cluster"] in part] for part in parts)
    # Leakage assertion
    seen=[{r.get("group") for r in part if r.get("group")} for part in out]
    assert not (seen[0]&seen[1] or seen[0]&seen[2] or seen[1]&seen[2]), "group leakage"
    return out
DatasetAdapter.split=_split_groups

def _dupes(self):
    from collections import defaultdict
    by=defaultdict(list)
    for r in self.rows:
        if r.get("sha256"): by[r["sha256"]].append(r["path"])
    return {h:ps for h,ps in by.items() if len(ps)>1}
DatasetAdapter.duplicate_content=_dupes

def _manifest_hash(self):
    import json as _j
    return hashlib.sha256(_j.dumps(self.rows,sort_keys=True,default=str).encode()).hexdigest()
DatasetAdapter.manifest_hash=_manifest_hash
