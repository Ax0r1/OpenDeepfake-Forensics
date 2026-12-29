"""Unknown-deepfake / open-set layer (research prototype, v1.1.0).

Generator-independent forensic features (frequency radial profile, noise,
ELA, channel statistics for images; spectral statistics for audio) are
compared with a reference distribution via a diagonal Mahalanobis distance
and an energy-style score. This is an anomaly/OOD *diagnostic*: it is not
trained on licensed deepfake datasets, its default reference is a broad
hand-set operating envelope, and a high OOD score means "unfamiliar -
do not call authentic", never "proven manipulated". Operators should fit
the reference (fit_reference) on their own authentic validation data and
choose thresholds on a separate split before any scientific claim.
"""
from __future__ import annotations
import math

# Broad operating envelope for natural camera images (feature: mean, sd).
IMAGE_REFERENCE = {
    "noise_cv": (0.8, 0.6), "ela_cv": (1.2, 0.8), "ela_mean": (4.0, 4.0),
    "hf_ratio": (0.95, 0.04), "blockiness": (1.15, 0.35),
    "channel_correlation": (0.9, 0.15), "sharpness": (10.0, 9.0),
    "freq_mid_ratio": (0.25, 0.18), "freq_high_ratio": (0.08, 0.07),
    "freq_slope": (-1.6, 0.9),
}
AUDIO_REFERENCE = {
    "spectral_flatness": (0.25, 0.25), "spectral_centroid_norm": (0.25, 0.2),
    "pitch_jitter": (0.03, 0.04), "silence_ratio": (0.2, 0.25),
}

def frequency_features(path):
    """Radial FFT energy profile + spectral slope (generator-independent)."""
    import numpy as np
    from PIL import Image
    im = Image.open(path).convert("L")
    if max(im.size) > 512:
        im.thumbnail((512, 512))
    g = np.asarray(im).astype("float64")
    g = g - g.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2
    h, w = g.shape
    y, x = np.ogrid[-h // 2:h - h // 2, -w // 2:w - w // 2]
    r = np.sqrt(x * x + y * y)
    rmax = max(r.max(), 1.0)
    total = F.sum() + 1e-12
    mid = float(F[(r >= 0.15 * rmax) & (r < 0.45 * rmax)].sum() / total)
    high = float(F[r >= 0.45 * rmax].sum() / total)
    # log-log radial slope over annuli
    radii, energies = [], []
    for lo in np.linspace(0.03, 0.9, 12):
        m = (r >= lo * rmax) & (r < (lo + 0.07) * rmax)
        if m.sum() > 4:
            radii.append(math.log(lo * rmax)); energies.append(math.log(F[m].mean() + 1e-12))
    slope = 0.0
    if len(radii) > 2:
        slope = float(np.polyfit(radii, energies, 1)[0])
    return {"freq_mid_ratio": mid, "freq_high_ratio": high, "freq_slope": slope}

def fit_reference(feature_rows):
    """Fit diagonal reference (mean, sd) from operator authentic data."""
    keys = sorted({k for row in feature_rows for k, v in row.items()
                   if isinstance(v, (int, float))})
    ref = {}
    for k in keys:
        vals = [float(r[k]) for r in feature_rows if isinstance(r.get(k), (int, float))]
        if len(vals) >= 2:
            mu = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1)) or 1e-6
            ref[k] = (mu, sd)
    return ref

def ood_score(features, reference):
    """Diagonal Mahalanobis distance -> bounded OOD score + per-feature z."""
    zs = {}
    for k, (mu, sd) in reference.items():
        v = features.get(k)
        if isinstance(v, (int, float)) and sd > 0:
            zs[k] = (float(v) - mu) / sd
    if not zs:
        return {"available": False, "ood_score": None, "mahalanobis": None,
                "feature_z": {}, "status": "INSUFFICIENT_EVIDENCE"}
    d2 = sum(z * z for z in zs.values()) / len(zs)
    dist = math.sqrt(d2)
    # Energy-style bounded mapping; threshold is operator-configurable.
    score = 1.0 - math.exp(-d2 / 4.0)
    return {"available": True, "ood_score": round(score, 4),
            "mahalanobis": round(dist, 4),
            "feature_z": {k: round(v, 3) for k, v in zs.items()},
            "features_used": sorted(zs), "reference": "operator_or_default_envelope",
            "calibration_status": "UNCALIBRATED_DIAGNOSTIC"}

def open_set_decision(fusion_score, ood, ood_threshold=0.75):
    """Distinguish known / unfamiliar / authentic-like / insufficient.
    Unfamiliar evidence is never labelled authentic."""
    if fusion_score is None or not ood.get("available"):
        return "INSUFFICIENT_EVIDENCE"
    unfamiliar = ood["ood_score"] >= ood_threshold
    if fusion_score > 0.60:
        return "KNOWN_OR_UNFAMILIAR_MANIPULATION_EVIDENCE" if unfamiliar else "KNOWN_MANIPULATION_EVIDENCE"
    if unfamiliar:
        return "UNFAMILIAR_OOD_INCONCLUSIVE"
    if fusion_score < 0.40:
        return "AUTHENTIC_LIKE_WITHIN_OPERATING_CONDITIONS"
    return "INCONCLUSIVE"

def analyze_ood(modules, image_path=None):
    """OOD from available module evidence (+ frequency features for images)."""
    out = {}
    img = (modules.get("image") or {}).get("evidence") or {}
    if img:
        feats = dict(img)
        if image_path:
            try:
                feats.update(frequency_features(image_path))
            except Exception:
                pass
        out["image"] = ood_score(feats, IMAGE_REFERENCE)
        out["image"]["frequency_features"] = {k: round(feats[k], 4) for k in
            ("freq_mid_ratio", "freq_high_ratio", "freq_slope") if k in feats}
    aud = (modules.get("audio") or {}).get("evidence") or {}
    if aud:
        out["audio"] = ood_score(aud, AUDIO_REFERENCE)
    scores = [v["ood_score"] for v in out.values() if v.get("available")]
    combined = max(scores) if scores else None
    return {"available": bool(scores), "ood_score": combined, "by_modality": out,
            "method": "diagonal-mahalanobis+energy over forensic features",
            "calibration_status": "UNCALIBRATED_DIAGNOSTIC",
            "note": "High OOD = unfamiliar/outside operating conditions, not proof of manipulation."}
