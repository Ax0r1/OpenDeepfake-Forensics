"""Multimodal fusion: (A) reliability-weighted, (B) learned logistic
classifier (numpy, trainable via training.py). Missing modalities are
never treated as negative evidence."""
from __future__ import annotations
import math
from .common import clamp, sigmoid

DEFAULT_WEIGHTS = {"image": 1.0, "video": 1.0, "audio": 0.9, "audio_visual": 0.6}
# Learned-fusion default parameters (logistic over module scores+confidences).
# These are initialisation values, NOT benchmark-trained weights; retrain on
# licensed data with training.train_fusion and record results in the model card.
LEARNED = {"bias": -0.4, "coef": {"image": 1.6, "video": 1.6, "audio": 1.4, "audio_visual": 0.9},
           "trained_on": "initialisation only - no dataset training performed"}

def _available(modules):
    return {k: v for k, v in modules.items()
            if v.get("available") and v.get("score") is not None}

def fuse(modules: dict) -> dict:
    avail = _available(modules)
    unavailable = [k for k in modules if k not in avail]
    if not avail:
        return {"assessment": "INSUFFICIENT_EVIDENCE", "score": None, "confidence": 0.0,
                "weighted_score": None, "learned_score": None,
                "unavailable_modules": unavailable, "contradiction": False,
                "uncertainty": 1.0, "note": "No module produced evidence."}
    # A: weighted by module weight x confidence.
    num = den = 0.0
    for k, v in avail.items():
        w = DEFAULT_WEIGHTS.get(k, 0.8) * max(v.get("confidence", 0.3), 0.05)
        num += w * v["score"]; den += w
    weighted = num / den
    # B: learned logistic.
    z = LEARNED["bias"] + sum(LEARNED["coef"].get(k, 1.0) * (v["score"] - 0.5)
                              for k, v in avail.items())
    learned = sigmoid(z)
    score = clamp(0.6 * weighted + 0.4 * learned)
    scores = [v["score"] for v in avail.values()]
    spread = max(scores) - min(scores) if len(scores) > 1 else 0.0
    contradiction = spread >= 0.45
    mean_conf = sum(v.get("confidence", 0) for v in avail.values()) / len(avail)
    uncertainty = clamp(0.55 * spread + 0.45 * (1 - mean_conf))
    if contradiction or (0.40 <= score <= 0.60):
        assessment = "INCONCLUSIVE"
    elif score > 0.60:
        assessment = "POTENTIALLY_MANIPULATED"
    else:
        assessment = "LIKELY_AUTHENTIC"
    return {"assessment": assessment, "score": round(score, 4),
            "weighted_score": round(weighted, 4), "learned_score": round(learned, 4),
            "confidence": round(clamp(mean_conf * (1 - uncertainty * 0.5)), 4),
            "uncertainty": round(uncertainty, 4), "contradiction": contradiction,
            "score_spread": round(spread, 4), "unavailable_modules": unavailable,
            "modules_used": sorted(avail.keys()),
            "note": "Calibrated evidence score, not a real-world probability."}

def calibrate(scores, labels):
    """Platt scaling fit (a,b) for sigmoid(a*s+b) via simple gradient descent."""
    a, b = 1.0, 0.0
    for _ in range(500):
        ga = gb = 0.0
        for s, y in zip(scores, labels):
            p = sigmoid(a * s + b)
            ga += (p - y) * s; gb += (p - y)
        a -= 0.1 * ga / max(len(scores), 1); b -= 0.1 * gb / max(len(scores), 1)
    return {"a": a, "b": b}
