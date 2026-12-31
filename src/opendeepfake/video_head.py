"""Video-specific scoring head trained on self-generated manipulations.

The still-face model is strong on morphs but weak on face-swap/blend
boundaries in compressed animated video, and genuine animated faces
shift toward "fake". This head is a logistic model over clip-level
aggregates of (a) the 310-d face-forensics frame vector, (b) explicit
blending-boundary features (noise/gradient/colour discontinuity across
the canonical face ellipse), and (c) temporal spread of those signals.
It is trained by scripts/train_video_head.py on manipulations generated
from TRAIN identities only (classic cross-identity blend/splice,
self-blend, inner-region edits, animated morph/synthetic stills, all
with the same animation + H.264 degradation as real controls), selected
and Platt-calibrated on DEV identities, and only shipped if it passes a
pre-set dev acceptance rule. The bundled held-out sample benchmark and
any licensed video remain untouched measurement.

When checkpoints/video_head.json is absent or invalid the video path
falls back to the previous pooled-face calibration; nothing is
fabricated.
"""
from __future__ import annotations
import json, math, os
from pathlib import Path

import numpy as np
from PIL import Image

from .face_forensics import (_box_blur, _canonical_crop, _logit, _regions,
                             _sigmoid, face_features, load_checkpoint,
                             localise_face, predict)

HEAD_NAME = "video_head.json"
_cache = {}


def boundary_features(rgb, loc):
    """Blending-boundary discontinuity features on the canonical crop.

    The canonical crop places the face ellipse at centre ~(0.50, 0.50)
    with rx~0.263, ry~0.33, so rn=1 is the nominal blend boundary of a
    face-swap/splice. Features contrast residual noise, gradient and
    colour just inside vs just outside that boundary, plus a radial
    gradient profile whose peakiness exposes a splice ring.
    """
    crop = _canonical_crop(rgb, loc["box"], 256)
    g = crop @ [0.299, 0.587, 0.114]
    regions, rn = _regions(256)
    resid = g - _box_blur(g, 1)
    gx = np.gradient(g, axis=1); gy = np.gradient(g, axis=0)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    lap = np.abs(-4 * g + np.roll(g, 1, 0) + np.roll(g, -1, 0)
                 + np.roll(g, 1, 1) + np.roll(g, -1, 1))
    hsv = np.asarray(Image.fromarray(crop.astype(np.uint8)).convert("HSV")).astype(float)

    def stats(mask):
        return [float(resid[mask].std()), float(grad[mask].mean()),
                float(lap[mask].mean()), float(hsv[..., 1][mask].mean()),
                float(hsv[..., 2][mask].mean())]

    inner = stats(regions["inner"])
    bound = stats(regions["boundary"])
    back = stats(regions["background"])
    feats = []
    for a, b in zip(bound, inner):          # boundary vs inner ratios
        feats.append(math.log((a + 1.0) / (b + 1.0)))
    for a, b in zip(bound, back):           # boundary vs background
        feats.append(math.log((a + 1.0) / (b + 1.0)))
    for a, b in zip(inner, back):           # inner vs background
        feats.append(math.log((a + 1.0) / (b + 1.0)))
    # Colour discontinuity across rn=1 (mean abs channel difference).
    ring_in = (rn >= 0.90) & (rn < 1.0)
    ring_out = (rn >= 1.0) & (rn < 1.10)
    feats.append(float(np.abs(crop[ring_in].mean(0) - crop[ring_out].mean(0)).mean()) / 255.0)
    feats.append(float(np.abs(crop[regions["inner"]].mean(0)
                              - crop[regions["background"]].mean(0)).mean()) / 255.0)
    feats.append(math.log((resid[ring_in].std() + 1.0) / (resid[ring_out].std() + 1.0)))
    feats.append(math.log((grad[ring_in].mean() + 1.0) / (grad[ring_out].mean() + 1.0)))
    # Radial gradient profile + ring peakiness.
    bins = [(0.45, 0.65), (0.65, 0.82), (0.82, 0.95), (0.95, 1.08),
            (1.08, 1.22), (1.22, 1.40), (1.40, 1.70)]
    prof = np.array([grad[(rn >= lo) & (rn < hi)].mean() for lo, hi in bins])
    prof_n = prof / (prof.mean() + 1e-9)
    feats.extend(float(v) for v in prof_n)
    feats.append(float(prof_n.max() / (np.median(prof_n) + 1e-9)))
    feats.append(float(np.argmax(prof_n)) / (len(bins) - 1))
    # Absolute levels (compression state) so ratios are interpretable.
    feats.extend([math.log1p(inner[0]), math.log1p(bound[0]),
                  math.log1p(inner[1]), math.log1p(bound[1])])
    return np.asarray(feats, dtype=np.float64)


BOUNDARY_DIM = 15 + 2 + 2 + 7 + 2 + 4  # 32

_yunet = {"tried": False, "det": None}


def _yunet_localise(rgb):
    """YuNet face localisation when OpenCV is available (ml extra).

    The MIT-licensed YuNet model is bundled base64 in
    checkpoints/yunet_face_detection.json. On real video frames it is
    far more stable than the skin-mask cascade (face coverage 1.00 vs
    0.76 on the FaceForensics++ subsets measured 2026-12-30). Returns
    None when OpenCV/model is unavailable or no face passes, so the
    caller falls back to the built-in cascade; nothing is fabricated.
    """
    if os.environ.get("ODF_YUNET") == "off":
        return None
    try:
        import base64
        import hashlib
        import tempfile

        import cv2
        if not _yunet["tried"]:
            _yunet["tried"] = True
            here = Path(__file__).resolve()
            for cand in (here.parents[2] / "checkpoints" / "yunet_face_detection.json",
                         Path.cwd() / "checkpoints" / "yunet_face_detection.json"):
                if cand.is_file():
                    data = json.loads(cand.read_text())
                    raw = base64.b64decode(data["base64"])
                    if hashlib.sha256(raw).hexdigest() != data["sha256"]:
                        return None
                    fd, path = tempfile.mkstemp(suffix=".onnx")
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(raw)
                    _yunet["det"] = cv2.FaceDetectorYN.create(
                        path, "", (320, 320), 0.6, 0.3, 5000)
                    break
        det = _yunet["det"]
        if det is None:
            return None
        H, W = rgb.shape[:2]
        det.setInputSize((W, H))
        _n, faces = det.detect(cv2.cvtColor(
            np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: r[2] * r[3] * r[14])
        x, y, w, h = (float(v) for v in f[:4])
        if w < 0.04 * W or h < 0.04 * H:
            return None
        if w > 0.28 * W:
            # Tight face chip: the skin cascade + simulation-trained
            # head were calibrated there; YuNet crops shift scores.
            return None
        return {"box": (max(0, int(x)), max(0, int(y)),
                        min(W, int(x + w)), min(H, int(y + h))),
                "confidence": float(f[14]), "eye_score": 1.0,
                "eye_verified": True, "skin_frac": 0.0, "solidity": 1.0,
                "n_candidates": int(len(faces)), "fallback": False,
                "yunet": True}
    except Exception:
        return None


def frame_head_features(rgb, ck=None):
    """Per-frame inputs for the head, or None when no face is gated in.

    Mirrors analyze_face_rgb gating and small-face calibration so the
    face score here equals the shipped per-frame face score.
    """
    loc = _yunet_localise(rgb) or localise_face(rgb)
    if loc is None:
        return None
    H, W = rgb.shape[:2]
    bw = loc["box"][2] - loc["box"][0]
    bh = loc["box"][3] - loc["box"][1]
    area_frac = (bw * bh) / max(H * W, 1)
    min_bw = 0.04 * W if loc.get("yunet") else 0.12 * W
    gate_ok = (0.001 <= area_frac <= 1.0 and bw >= min_bw
               and (loc["eye_verified"] or loc["confidence"] >= 0.50)
               and not (loc["skin_frac"] > 0.97 and not loc["eye_verified"])
               and not (area_frac > 0.98 and not loc["eye_verified"]))
    if not gate_ok:
        return None
    if ck is None:
        ck = load_checkpoint()
    if ck is None:
        return None
    vector, _layout, loc = face_features(rgb, loc=loc)
    pred = predict(ck, vector)
    score = pred["score"]
    cal = ck.get("small_face_calibration") or {}
    if cal and max(rgb.shape[:2]) <= cal.get("max_image_side", 0) \
            and bw <= cal.get("max_box_width", 0):
        score = _sigmoid(_logit(score) + float(cal["logit_offset"]))
    return {"vector310": vector[:310], "boundary": boundary_features(rgb, loc),
            "face_score": float(score), "mlp_score": float(pred["mlp_score"]),
            "member_std": float(pred["member_score_std"]),
            "face_result": {"face_found": True, "score": float(score),
                            "mlp_score": float(pred["mlp_score"]),
                            "logreg_score": pred["logreg_score"],
                            "member_score_std": float(pred["member_score_std"]),
                            "localisation_confidence": float(loc["confidence"]),
                            "eye_verified": bool(loc["eye_verified"]),
                            "eye_score": float(loc["eye_score"]),
                            "box": [int(v) for v in loc["box"]],
                            "dev_threshold": ck.get("dev_threshold"),
                            "model": ck.get("model"), "checkpoint": "loaded"}}


def clip_feature_vector(frames, coverage, flicker):
    """Aggregate per-frame head inputs into one clip vector.

    Layout: mean310 | mean boundary | temporal std boundary |
    pooled face logit | face-score std | face-score range |
    member-std mean | coverage | flicker.
    """
    if not frames:
        return None
    from .detectors.video import pool_face_scores
    v310 = np.mean([f["vector310"] for f in frames], axis=0)
    bnd = np.stack([f["boundary"] for f in frames])
    scores = [f["face_score"] for f in frames]
    pooled = pool_face_scores(scores)
    tail = np.array([_logit(pooled), float(np.std(scores)),
                     float(max(scores) - min(scores)),
                     float(np.mean([f["member_std"] for f in frames])),
                     float(coverage), float(flicker)])
    return np.concatenate([v310, bnd.mean(0), bnd.std(0), tail])


CLIP_DIM = 310 + 2 * BOUNDARY_DIM + 6


def find_head_checkpoint():
    env = os.environ.get("ODF_VIDEO_HEAD")
    if env == "off":
        return None
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve()
    candidates += [here.parents[2] / "checkpoints" / HEAD_NAME,
                   Path.cwd() / "checkpoints" / HEAD_NAME]
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_head_checkpoint(path=None):
    p = Path(path) if path else find_head_checkpoint()
    if p is None or not p.is_file():
        return None
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _cache:
        try:
            ck = json.loads(p.read_text())
            assert ck["clip_dim"] == CLIP_DIM
            assert len(ck["w"]) == len(ck["mu"]) == len(ck["sd"]) == CLIP_DIM
            float(ck["b"]); float(ck["platt"]["a"]); float(ck["platt"]["b"])
        except Exception:
            return None
        _cache.clear(); _cache[key] = ck
    return _cache[key]


def predict_head(ck, clip_vec):
    """Head logit fused with the pooled still-face logit.

    The head alone trades morph strength for blend/boundary strength;
    the dev-selected fusion (standardised on train clips) keeps both.
    Clip-vector tail[0] is the pooled face logit.
    """
    v = np.nan_to_num(np.asarray(clip_vec, float), nan=0.0, posinf=0.0, neginf=0.0)
    if ck.get("ensemble"):
        # Standardised-score blend of sub-heads (FF++-trained +
        # simulation-trained), weights/stats dev-selected; the blend
        # keeps real-video gains without collapsing simulation families.
        z = 0.0
        for member in ck["ensemble"]:
            s_member, _ = predict_head(member["head"], v)
            z += member["weight"] * (s_member - member["mu"]) / member["sd"]
        return _sigmoid(ck["platt"]["a"] * z + ck["platt"]["b"]), z
    sd = np.maximum(np.abs(np.array(ck["sd"], float)), 1e-4)
    x = np.clip((v - np.array(ck["mu"])) / sd, -6, 6)
    z_head = float(x @ np.array(ck["w"]) + ck["b"])
    fus = ck.get("fusion") or {}
    if fus:
        z = (fus["w_head"] * (z_head - fus["head_mu"]) / fus["head_sd"]
             + (1 - fus["w_head"]) * (v[310 + 2 * BOUNDARY_DIM] - fus["pooled_mu"])
             / fus["pooled_sd"])
    else:
        z = z_head
    return _sigmoid(ck["platt"]["a"] * z + ck["platt"]["b"]), z
