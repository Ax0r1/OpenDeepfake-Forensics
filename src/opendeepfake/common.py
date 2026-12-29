"""Shared types. Scores are evidence indicators, never proof."""
from __future__ import annotations
import hashlib, json, math, uuid
from dataclasses import dataclass, field, asdict

VERSION = "1.1.0"
CATEGORIES = ("LIKELY_AUTHENTIC", "POTENTIALLY_MANIPULATED", "INCONCLUSIVE", "INSUFFICIENT_EVIDENCE")

def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, x))))

def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def new_id(prefix="analysis"):
    return f"{prefix}-{uuid.uuid4().hex[:16]}"

@dataclass
class ModuleResult:
    module: str
    available: bool
    score: float | None = None          # manipulation-evidence score 0..1
    confidence: float = 0.0
    evidence: dict = field(default_factory=dict)
    limitations: list = field(default_factory=list)
    method: str = ""
    model_version: str = VERSION
    # DSP signal statistics are diagnostic evidence, NOT a trained
    # deepfake classifier. Only a validated pretrained model may set
    # evidence_kind="trained_model" / operational_classifier=True.
    evidence_kind: str = "diagnostic_signal"
    operational_classifier: bool = False
    def to_dict(self):
        d = asdict(self)
        if d["score"] is not None:
            d["score"] = round(clamp(d["score"]), 4)
        d["confidence"] = round(clamp(d["confidence"]), 4)
        return d

@dataclass
class Report:
    analysis_id: str
    file_name: str
    file_hash: str
    file_size: int
    media_type: str
    timestamp: float
    modules: dict
    fusion: dict
    provenance: dict
    overall_assessment: str
    limitations: list = field(default_factory=list)
    reproducibility: dict = field(default_factory=dict)
    schema_version: str = "1.0"
    disclaimer: str = ("Probabilistic evidence only. This report is not definitive proof that media "
                       "is authentic or manipulated. Human forensic review is required.")
    def to_dict(self):
        return asdict(self)
    def to_json(self, indent=2):
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False, default=str)
