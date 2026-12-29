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
                         "group": row.get("group") or row["path"],
                         "identity": row.get("identity", "")}
                if verify_files:
                    p = Path(entry["path"])
                    entry["exists"] = p.is_file()
                    entry["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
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
