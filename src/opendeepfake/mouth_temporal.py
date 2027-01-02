"""Mouth-crop temporal members for the video ensemble (optional).

Two RBF kernel-ridge members over dense mouth-crop temporal
features, trained on FaceForensics++ c23 train+train2 (1,728 videos,
288/family incl. FaceShifter; dev 192 for centring/weight selection;
200-video benchmark untouched, measurement only; no Celeb-DF
training/tuning):

- ``mouthHcClip`` (weight 0.30): 2,148-d handcrafted temporal
  features (per-frame mouth/face series, diff/jitter/FFT/autocorr
  descriptors, static texture mean/std/diff, fixed random
  temporal-conv filters, interpolation-residual / frame-diff /
  dark-blob / phase-shift dynamics) concatenated with the mean
  CLIP ViT-L/14 embedding of 2 mouth crops (768-d).
- ``mouthHc`` (weight 0.10): the same 2,148-d handcrafted features
  alone.
- ``mouthTight75`` (weight 0.10) + ``mouthTight55`` (weight
  0.05, centre 55% crop): the same 2,148-d handcrafted
  features over a tighter mouth crop (centre 75% of the 96x96
  mouth crop, resized back to 96x96; effective side 0.71*face
  width instead of 0.95), RBF kernel ridge gamma=1/4000,
  lambda=0.3, all-fake targets, full 1,728-vector int8-quantised
  support. Added 2027-01-02 for tight-chip faces whose mouth
  signal was diluted by the wide crop (NeuralTextures 339_392
  scored 0.0003 in the shipped protocol); crop/weight choice used
  dev member evidence with conservative weights and the untouched
  benchmark only as a no-regression guardrail measurement. Shipped
  12-frame re-run: AUC 0.9380 -> 0.9417, NeuralTextures 0.8919 ->
  0.9006, no family regression; 339_392 itself still scores
  near zero (0.0002).
- ``mouthRidgeAll`` (weight 0.20, ``checkpoints/mouth_ridge.json``):
  all-fake linear ridge (lambda=1000) over the same
  ``mouthHcClip`` vector (2,148-d handcrafted + 768-d mean CLIP
  mouth embedding), standardised with the shipped feat_mu/feat_sd,
  clipped at +-8, handcrafted block scaled by sqrt(1000/2148) and
  CLIP block by sqrt(1000/768); centre 0.749675 / sd 0.257945 from
  dev192 ensemble-applied rows. Added 2027-01-02 under a
  pre-registered no-regression guardrail (dev selection, untouched
  benchmark measurement only, Platt and NOT_APPLIED unchanged, no
  Celeb-DF training/tuning): shipped-protocol bench200 AUC
  0.9417 -> 0.9463, TPR flat 130/160, TNR 37/40 -> 38/40,
  balanced 0.8688 -> 0.8812, NeuralTextures AUC 0.9006 -> 0.9094
  (NeuralTextures TP 28 -> 27). Headroom at flat bench TPR, not a
  TPR-0.90 result.
- ``mouthClipMeanDiff`` (weight 0.20): CLIP mouth embedding mean
  plus first-minus-last difference (768+768-d), RBF kernel ridge
  gamma=1/6000 on the same 768-support subset; hyperparameters and
  weight selected on dev composite only. Reconstruction benchmark
  NeuralTextures 0.899 -> 0.907, AUC 0.9470 -> 0.9528, no family
  regression; no Celeb-DF training/tuning.

Family targets were original 0, NeuralTextures 1, Deepfakes 0.7,
other fakes 0.5, so the members are NeuralTextures-focused without
being anti-other-family. Kernel gamma=1/4000, lambda=0.3,
family-balanced sample weights; members are centred by the dev
class-balanced mean and scaled by dev sd, then added in the
ensemble z-space with the shipped Platt calibration unchanged.

Packaging: the exact kernel members need all 1,728 support vectors
(13-18 MB binary each), which cannot ship in this text-only
repository. ``checkpoints/mouth_temporal.json`` therefore ships a
subset-of-regressors approximation: a family-stratified subset of
the support vectors, int8-quantised, zlib-compressed and base64
encoded as text (the same pattern as the bundled YuNet model),
with coefficients refit on the training split only. The subset
size was selected on dev fidelity/blend guardrails, not on the
benchmark; the measured dev/benchmark effect of the approximation
is recorded in the checkpoint and MODEL_CARD.md.

Absent-member behaviour mirrors the other optional ensemble
members: without OpenCV, the bundled YuNet model, the checkpoint,
the CLIP model (for ``mouthHcClip``), or enough detected mouth
frames, the members are simply absent and the ensemble score is
exactly the previous score. No score is fabricated. Extraction is
bounded: at most 64 sampled frames (step 2, i.e. the first 128
decoded frames), YuNet landmarks every 4th sampled frame at half
resolution, 2 CLIP mouth crops.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import zlib
from pathlib import Path

import numpy as np

CONFIG_NAME = "mouth_temporal.json"
STEP, CAP = 2, 64          # sampled frames: every 2nd, at most 64
MIN_FRAMES = 24            # below this the temporal features are noise
MIN_COVERAGE = 0.5         # fraction of sampled frames with a face
_cache = {}
_yunet = {"tried": False, "det": None}


def load_mouth_config():
    """Checkpoint dict, or None when disabled/absent/invalid."""
    env = os.environ.get("ODF_MOUTH_TEMPORAL")
    if env == "off":
        return None
    here = Path(__file__).resolve()
    candidates = [Path(env)] if env else [
        here.parents[2] / "checkpoints" / CONFIG_NAME,
        Path.cwd() / "checkpoints" / CONFIG_NAME]
    for c in candidates:
        if c.is_file():
            try:
                cfg = json.loads(c.read_text())
                for k in ("gamma", "feat_mu", "feat_sd", "support",
                          "members"):
                    cfg[k]
                if not cfg.get("tight_members"):
                    tight_members = []
                    for tight_path in sorted(
                            c.parent.glob("mouth_tight*.json"), reverse=True):
                        tight = json.loads(tight_path.read_text())
                        tight_members.extend(tight["tight_members"])
                    if tight_members:
                        cfg["tight_members"] = tight_members
                if not cfg.get("ridge_member"):
                    ridge_path = c.parent / "mouth_ridge.json"
                    if ridge_path.is_file():
                        ridge = json.loads(ridge_path.read_text())
                        if ridge.get("ridge_member"):
                            cfg["ridge_member"] = ridge["ridge_member"]
                return cfg
            except Exception:
                return None
    return None


def _support(cfg, sup=None):
    """Decoded float support matrix (cached), or None if corrupt."""
    sup = cfg["support"] if sup is None else sup
    key = sup.get("sha256")
    if key in _cache:
        return _cache[key]
    try:
        raw = zlib.decompress(base64.b64decode(sup["base64"]))
        if hashlib.sha256(raw).hexdigest() != key:
            return None
        q = np.frombuffer(raw, dtype=np.uint8).reshape(sup["shape"])
        lo, hi = float(sup["lo"]), float(sup["hi"])
        arr = q.astype(np.float64) / 255.0 * (hi - lo) + lo
    except Exception:
        return None
    _cache[key] = arr
    return arr


def mouth_scores(cfg, hc_feat, clip_mouth_emb, clip_mouth_pair=None,
                 tight_feat=None):
    """Raw member scores {name: score}; absent members are omitted.

    ``hc_feat`` is the 2,148-d handcrafted vector; ``clip_mouth_emb``
    is the 768-d mean CLIP embedding of the mouth crops, or None
    (then only the handcrafted member can score).
    """
    if cfg is None or hc_feat is None:
        return {}
    support = _support(cfg)
    if support is None:
        return {}
    mu = np.asarray(cfg["feat_mu"], float)
    sd = np.maximum(np.asarray(cfg["feat_sd"], float), 1e-9)
    out = {}
    for member in cfg["members"]:
        dims = int(member["dims"])
        if dims > len(hc_feat) and clip_mouth_emb is None:
            continue
        vec = np.asarray(hc_feat, float)
        if dims > len(vec):
            if clip_mouth_emb is None or len(clip_mouth_emb) < dims - len(vec):
                continue
            vec = np.concatenate([vec, np.asarray(clip_mouth_emb, float)])
        vec = vec[:dims]
        if len(vec) != dims or support.shape[1] < dims:
            continue
        x = np.clip((vec - mu[:dims]) / sd[:dims], -6, 6)
        a = support[:, :dims]
        d2 = np.maximum((x * x).sum() + (a * a).sum(1) - 2.0 * (a @ x), 0)
        kern = np.exp(-float(cfg["gamma"]) * d2)
        out[member["name"]] = float(
            kern @ np.asarray(member["coef"], float) + member["bias"])
    ridge = cfg.get("ridge_member")
    if ridge is not None and clip_mouth_emb is not None:
        vec = np.concatenate([np.asarray(hc_feat, float),
                              np.asarray(clip_mouth_emb, float)])
        dims = int(ridge["dims"])
        hc_dims = int(ridge.get("hc_dims", 2148))
        if len(vec) == dims and len(mu) >= dims:
            x = np.clip((vec - mu[:dims]) / sd[:dims],
                        -float(ridge.get("clip_value", 8.0)),
                        float(ridge.get("clip_value", 8.0)))
            x[:hc_dims] *= float(ridge["hc_block_scale"])
            x[hc_dims:] *= float(ridge["clip_block_scale"])
            coef = np.asarray(ridge["coef"], float)
            if len(coef) == dims:
                out[ridge["name"]] = float(x @ coef + ridge["bias"])
    extra = cfg.get("clip_diff_member")
    if extra is not None and clip_mouth_pair is not None:
        pair = np.asarray(clip_mouth_pair, float)
        if pair.shape == (2, 768):
            vec = np.concatenate([pair.mean(0), pair[0] - pair[1]])
            mu_e = np.asarray(extra["feat_mu"], float)
            sd_e = np.maximum(np.asarray(extra["feat_sd"], float), 1e-9)
            sup_e = _support(cfg, extra["support"])
            if sup_e is not None and len(vec) == int(extra["dims"]):
                x = np.clip((vec - mu_e) / sd_e, -6, 6)
                d2 = np.maximum((x * x).sum() + (sup_e * sup_e).sum(1)
                                - 2.0 * (sup_e @ x), 0)
                kern = np.exp(-float(extra["gamma"]) * d2)
                out[extra["name"]] = float(
                    kern @ np.asarray(extra["coef"], float)
                    + extra["bias"])
    tight_members = cfg.get("tight_members") or (
        [cfg["tight_member"]] if cfg.get("tight_member") else [])
    for tight in tight_members:
        feat = (tight_feat.get(tight["name"])
                if isinstance(tight_feat, dict) else tight_feat)
        if feat is None:
            continue
        vec = np.asarray(feat, float)
        if len(vec) == int(tight["dims"]):
            mu_t = np.asarray(tight["feat_mu"], float)
            sd_t = np.maximum(np.asarray(tight["feat_sd"], float), 1e-9)
            sup_t = _support(cfg, tight["support"])
            if sup_t is not None:
                x = (vec - mu_t) / sd_t
                d2 = np.maximum((x * x).sum() + (sup_t * sup_t).sum(1)
                                - 2.0 * (sup_t @ x), 0)
                kern = np.exp(-float(tight["gamma"]) * d2)
                out[tight["name"]] = float(
                    kern @ np.asarray(tight["coef"], float)
                    + tight["bias"])
    return out


def mouth_contribution(cfg, hc_feat, clip_mouth_emb, clip_mouth_pair=None,
                       tight_feat=None):
    """Weighted z-space contribution, or None if no member scored.

    Both members must score for the contribution to apply: the
    weights (0.30/0.10) were dev-selected for the pair, so a lone
    member is not silently substituted at pair weight.
    """
    scores = mouth_scores(cfg, hc_feat, clip_mouth_emb, clip_mouth_pair,
                          tight_feat=tight_feat)
    members = list(cfg["members"])
    if cfg.get("ridge_member") is not None:
        members.append(cfg["ridge_member"])
    if cfg.get("clip_diff_member") is not None:
        members.append(cfg["clip_diff_member"])
    tight_members = cfg.get("tight_members") or (
        [cfg["tight_member"]] if cfg.get("tight_member") else [])
    if tight_feat is not None:
        members.extend(tight_members)
    if len(scores) != len(members):
        return None
    return float(sum(
        m["weight"] * (scores[m["name"]] - m["centre"]) / m["score_sd"]
        for m in members))


def tight_mouth_crops(mouth, frac=0.75):
    """Centre-crop mouth96 to ``frac`` and resize back to 96x96.

    The wide mouth crop (side 0.95*face width) dilutes the mouth
    signal on tight-chip faces; the tight member was trained on
    exactly this derivation of the cached wide crops.
    """
    try:
        import cv2
    except Exception:
        return None
    if mouth is None or len(mouth) == 0:
        return None
    side = int(round(mouth.shape[1] * frac))
    a = (mouth.shape[1] - side) // 2
    return np.stack([cv2.resize(
        mouth[i, a:a + side, a:a + side], (96, 96),
        interpolation=cv2.INTER_LINEAR) for i in range(len(mouth))])


# ------------------------------------------------------------------
# Bounded dense mouth extraction (YuNet landmarks, median-smoothed)
# ------------------------------------------------------------------

def _detector():
    if os.environ.get("ODF_YUNET") == "off":
        return None
    try:
        import cv2
    except Exception:
        return None
    if not _yunet["tried"]:
        _yunet["tried"] = True
        try:
            import tempfile
            here = Path(__file__).resolve()
            for cand in (here.parents[2] / "checkpoints"
                         / "yunet_face_detection.json",
                         Path.cwd() / "checkpoints"
                         / "yunet_face_detection.json"):
                if cand.is_file():
                    data = json.loads(cand.read_text())
                    raw = base64.b64decode(data["base64"])
                    if hashlib.sha256(raw).hexdigest() != data["sha256"]:
                        return None
                    fd, path = tempfile.mkstemp(suffix=".onnx")
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(raw)
                    _yunet["det"] = cv2.FaceDetectorYN.create(
                        path, "", (640, 480), 0.6, 0.3, 5000)
                    break
        except Exception:
            _yunet["det"] = None
    return _yunet["det"]


def _medfilt(a, k=5):
    a = np.asarray(a, float)
    n = len(a)
    out = a.copy()
    h = k // 2
    for i in range(n):
        out[i] = np.median(a[max(0, i - h):min(n, i + h + 1)], axis=0)
    return out


def _crop_sq(cv2, frame, cx, cy, side, sz):
    h, w = frame.shape[:2]
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
    patch = frame[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if pad_l or pad_t or pad_r or pad_b:
        patch = cv2.copyMakeBorder(patch, pad_t, pad_b, pad_l, pad_r,
                                   cv2.BORDER_REPLICATE)
    return cv2.resize(patch, (sz, sz), interpolation=cv2.INTER_AREA)


def extract_mouth_crops(video_path):
    """(mouth96, face64, geom) RGB arrays, or None when absent.

    Bounded: reads at most CAP*STEP decoded frames. Returns None
    without OpenCV/YuNet, on decode failure, with fewer than
    MIN_FRAMES sampled frames, or when face coverage is below
    MIN_COVERAGE -- the caller then treats the members as absent.
    """
    det = _detector()
    if det is None:
        return None
    try:
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        frames, idx = [], 0
        try:
            if not cap.isOpened():
                return None
            while len(frames) < CAP and idx < CAP * STEP:
                if idx % STEP == 0:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    frames.append(fr)
                elif not cap.grab():
                    break
                idx += 1
        finally:
            cap.release()
        if len(frames) < MIN_FRAMES:
            return None
        rows, last = [], None
        for i, fr in enumerate(frames):
            if i % 4 == 0 or last is None:
                h, w = fr.shape[:2]
                small = cv2.resize(fr, (max(w // 2, 1), max(h // 2, 1)))
                det.setInputSize((small.shape[1], small.shape[0]))
                _n, faces = det.detect(small)
                if faces is not None and len(faces):
                    f = max(faces,
                            key=lambda r: r[2] * r[3] * r[14]).astype(float)
                    f[:14] *= 2.0
                    last = f
            rows.append(last.copy() if last is not None
                        else np.full(15, np.nan))
        rows = np.array(rows)
        valid = ~np.isnan(rows[:, 0])
        if valid.sum() < 8 or valid.mean() < MIN_COVERAGE:
            return None
        t = np.arange(len(rows))
        for c in range(15):
            rows[:, c] = np.interp(t, t[valid], rows[valid, c])
        sm = _medfilt(rows[:, :14], 5)
        mouth_c = (sm[:, 10:12] + sm[:, 12:14]) / 2.0
        face_c = sm[:, :2] + sm[:, 2:4] / 2.0
        mouth_w = np.linalg.norm(rows[:, 10:12] - rows[:, 12:14], axis=1)
        eye_d = np.linalg.norm(rows[:, 4:6] - rows[:, 6:8], axis=1)
        nose_mouth = np.linalg.norm(
            rows[:, 8:10] - (rows[:, 10:12] + rows[:, 12:14]) / 2, axis=1)
        geom = np.stack([
            mouth_w / np.maximum(rows[:, 2], 1),
            eye_d / np.maximum(rows[:, 2], 1),
            nose_mouth / np.maximum(rows[:, 3], 1),
            (mouth_c[:, 0] - rows[:, 0]) / np.maximum(rows[:, 2], 1),
            (mouth_c[:, 1] - rows[:, 1]) / np.maximum(rows[:, 3], 1),
            rows[:, 2] / 640.0, rows[:, 3] / 480.0, rows[:, 14],
        ], axis=1).astype(np.float32)
        mouth = np.stack([_crop_sq(cv2, frames[i], mouth_c[i, 0],
                                   mouth_c[i, 1], 0.95 * sm[i, 2], 96)
                          for i in range(len(frames))])
        face = np.stack([_crop_sq(cv2, frames[i], face_c[i, 0],
                                  face_c[i, 1],
                                  1.35 * max(sm[i, 2], sm[i, 3] * 0.8), 64)
                         for i in range(len(frames))])
        # cv2 gives BGR; features were trained on RGB.
        return (mouth[:, :, :, ::-1].copy(), face[:, :, :, ::-1].copy(),
                geom)
    except Exception:
        return None


# ------------------------------------------------------------------
# Handcrafted temporal features v1 (1,616-d) + v2 (532-d) = 2,148-d
# ------------------------------------------------------------------

def _gray(rgb):
    return rgb.astype(np.float32) @ np.array(
        [0.299, 0.587, 0.114], np.float32)


def _series_stats(s):
    s = np.asarray(s, float)
    if len(s) < 8:
        return np.zeros(28)
    out = [s.mean(), s.std(), np.median(s),
           np.percentile(s, 90) - np.percentile(s, 10)]
    for lag in (1, 2, 4):
        d = np.diff(s) if lag == 1 else s[lag:] - s[:-lag]
        out += [np.abs(d).mean(), d.std(), np.percentile(np.abs(d), 90)]
    d2 = np.diff(s, n=2)
    out += [np.abs(d2).mean(), d2.std()]
    d = np.diff(s)
    out += [np.mean(np.diff(np.sign(d + 1e-9)) != 0)]
    x = s - s.mean()
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    if p.sum() > 0:
        p = p[1:] / p[1:].sum()
        out += [float(b.sum()) for b in np.array_split(p, 6)]
    else:
        out += [0.0] * 6
    denom = (x * x).sum() + 1e-9
    for lag in (1, 2, 3, 4):
        out.append(float((x[:-lag] * x[lag:]).sum() / denom))
    out += [float(np.abs(d).mean() / (s.std() + 1e-6)),
            float(s.std() / (abs(s.mean()) + 1e-6))]
    return np.array(out, float)


def _frame_series(mouth, face, geom):
    m = _gray(mouth) / 255.0
    f = _gray(face) / 255.0
    t = len(m)
    centre = m[:, 36:60, 24:72]
    upper = m[:, 12:36, 24:72]
    lower = m[:, 60:84, 24:72]
    face_upper = f[:, 8:28, 16:48]
    face_lower = f[:, 40:60, 16:48]

    def hf(a):
        return (np.abs(np.diff(a, axis=2)).mean(axis=(1, 2))
                + np.abs(np.diff(a, axis=1)).mean(axis=(1, 2)))

    def lap(a):
        c = a[:, 1:-1, 1:-1]
        return np.abs(4 * c - a[:, :-2, 1:-1] - a[:, 2:, 1:-1]
                      - a[:, 1:-1, :-2] - a[:, 1:-1, 2:]).mean(axis=(1, 2))

    rgb = mouth.astype(np.float32) / 255.0
    s = {}
    s["m_mean"] = m.mean(axis=(1, 2))
    s["m_std"] = m.std(axis=(1, 2))
    s["centre_mean"] = centre.mean(axis=(1, 2))
    s["centre_dark"] = (centre < 0.25).mean(axis=(1, 2))
    s["centre_dark2"] = (centre < 0.4).mean(axis=(1, 2))
    s["centre_std"] = centre.std(axis=(1, 2))
    s["upper_mean"] = upper.mean(axis=(1, 2))
    s["lower_mean"] = lower.mean(axis=(1, 2))
    s["contrast_cu"] = centre.mean(axis=(1, 2)) - upper.mean(axis=(1, 2))
    s["contrast_cl"] = centre.mean(axis=(1, 2)) - lower.mean(axis=(1, 2))
    s["m_hf"] = hf(m)
    s["centre_hf"] = hf(centre)
    s["upper_hf"] = hf(upper)
    s["m_lap"] = lap(m)
    s["centre_lap"] = lap(centre)
    s["face_mean"] = f.mean(axis=(1, 2))
    s["face_upper_hf"] = hf(face_upper)
    s["face_lower_hf"] = hf(face_lower)
    s["hf_ratio"] = s["centre_hf"] / (s["face_upper_hf"] + 1e-6)
    s["dark_ratio"] = s["centre_dark"] / ((face_upper < 0.25).mean(axis=(1, 2)) + 0.01)
    s["red"] = (rgb[:, 36:60, 24:72, 0].mean(axis=(1, 2))
                - rgb[:, 36:60, 24:72, 1].mean(axis=(1, 2)))
    s["chroma_std"] = (rgb.max(axis=3) - rgb.min(axis=3))[:, 36:60, 24:72].mean(axis=(1, 2))

    def motion(a):
        d = np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))
        return np.concatenate([[d[0]], d]) if len(d) else np.zeros(t)

    s["motion_mouth"] = motion(centre)
    s["motion_upper"] = motion(upper)
    s["motion_faceupper"] = motion(face_upper)
    s["motion_ratio"] = s["motion_mouth"] / (s["motion_faceupper"] + 1e-6)
    s["motion_diff"] = s["motion_mouth"] - s["motion_faceupper"]
    names = ["g_mouthw", "g_eyed", "g_nosemouth", "g_mx", "g_my",
             "g_fw", "g_fh", "g_conf"]
    for i, nm in enumerate(names):
        if geom.shape[0] == t:
            s[nm] = geom[:, i].astype(float)
    return s


def _static_texture(mouth):
    m = _gray(mouth) / 255.0
    feats = []
    c = m[:, 24:72, 24:72]
    spec = np.abs(np.fft.fftshift(
        np.fft.fft2(c - c.mean(axis=(1, 2), keepdims=True)), axes=(1, 2)))
    yy, xx = np.mgrid[-24:24, -24:24]
    r = np.sqrt(xx ** 2 + yy ** 2)
    for lo, hi in [(1, 4), (4, 9), (9, 15), (15, 24)]:
        mask = (r >= lo) & (r < hi)
        feats.append(np.log1p((spec[:, mask] ** 2).mean(axis=1)))
    gx = np.diff(m[:, 36:60, :], axis=2)[:, :-1, :]
    gy = np.diff(m[:, 36:60, :], axis=1)[:, :, :-1]
    mag = np.sqrt(gx ** 2 + gy ** 2)
    ang = (np.arctan2(gy, gx) + np.pi) / (2 * np.pi)
    for b in range(8):
        w = mag * ((ang >= b / 8) & (ang < (b + 1) / 8))
        feats.append(w.mean(axis=(1, 2)) / (mag.mean(axis=(1, 2)) + 1e-9))
    cc = m[:, 1:-1, 1:-1]
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1),
                   (-1, -1), (1, 1), (-1, 1), (1, -1)]:
        hm = m.shape[1]
        nb = m[:, 1 + dy:hm - 1 + dy, 1 + dx:hm - 1 + dx]
        nb = nb[:, :cc.shape[1], :cc.shape[2]]
        feats.append((nb > cc[:, :nb.shape[1], :nb.shape[2]]).mean(axis=(1, 2)))
    a = np.stack(feats, axis=1)
    return np.concatenate([a.mean(0), a.std(0),
                           np.abs(np.diff(a, axis=0)).mean(0)])


def _temporal_conv_filters():
    rng = np.random.default_rng(20270101)
    filters = []
    for _ in range(96):
        kt = int(rng.choice([3, 5, 7]))
        f = rng.normal(0, 1, (kt, 3, 3)).astype(np.float32)
        f /= np.linalg.norm(f) + 1e-9
        filters.append(f)
    return filters


_FILTERS = _temporal_conv_filters()


def _temporal_conv_feats(mouth):
    m = _gray(mouth) / 255.0
    t = len(m)
    small = m.reshape(t, 16, 6, 16, 6).mean(axis=(2, 4)).astype(np.float32)
    small = small - small.mean(axis=(1, 2), keepdims=True)
    diff = np.concatenate([np.zeros((1, 16, 16), np.float32),
                           np.diff(small, axis=0)], axis=0)
    out = []
    for ch in (small, diff * 3.0):
        pad = np.pad(ch, ((0, 0), (1, 1), (1, 1)), mode="edge")
        patches = np.stack([pad[:, dy:dy + 16, dx:dx + 16]
                            for dy in range(3) for dx in range(3)], axis=-1)
        patches = patches.reshape(t, 256, 9)
        for kt in (3, 5, 7):
            filts = np.stack([f for f in _FILTERS if f.shape[0] == kt])
            fmat = filts.reshape(len(filts), kt * 9)
            if t >= kt:
                w = np.concatenate(
                    [patches[dt:dt + t - kt + 1] for dt in range(kt)], axis=-1)
            else:
                w = np.concatenate([patches[:1]] * kt, axis=-1)
            resp = np.maximum(w.reshape(-1, kt * 9) @ fmat.T, 0)
            out += list(resp.mean(0)) + list(resp.max(0)) + list(resp.std(0))
    return np.array(out, float)


def _phase_shift(a, b):
    fa = np.fft.fft2(a - a.mean())
    fb = np.fft.fft2(b - b.mean())
    r = fa * np.conj(fb)
    r /= (np.abs(r) + 1e-9)
    corr = np.fft.ifft2(r).real
    iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
    if iy > corr.shape[0] // 2:
        iy -= corr.shape[0]
    if ix > corr.shape[1] // 2:
        ix -= corr.shape[1]
    return ix, iy, corr.max()


def _features_v2(mouth, face):
    m = _gray(mouth) / 255.0
    f = _gray(face) / 255.0
    centre = m[:, 36:60, 24:72]
    upper = m[:, 12:36, 24:72]
    face_upper = f[:, 8:28, 16:48]
    s = {}

    def resid(a):
        r = np.abs(a[1:-1] - 0.5 * (a[:-2] + a[2:])).mean(axis=(1, 2))
        return np.concatenate([[r[0]], r, [r[-1]]])

    s["resid_centre"] = resid(centre)
    s["resid_upper"] = resid(upper)
    s["resid_faceupper"] = resid(face_upper)
    s["resid_ratio"] = s["resid_centre"] / (s["resid_faceupper"] + 1e-6)
    s["resid_diff"] = s["resid_centre"] - s["resid_upper"]
    d = np.abs(np.diff(m, axis=0))
    dc = np.abs(np.diff(centre, axis=0))
    s["diff_mean"] = np.concatenate([[0], d.mean(axis=(1, 2))])
    s["diff_p95"] = np.concatenate(
        [[0], np.percentile(d.reshape(len(d), -1), 95, axis=1)])
    s["diff_centre"] = np.concatenate([[0], dc.mean(axis=(1, 2))])
    s["diff_centre_p95"] = np.concatenate(
        [[0], np.percentile(dc.reshape(len(dc), -1), 95, axis=1)])
    gd = (np.abs(np.diff(dc, axis=2)).mean(axis=(1, 2))
          + np.abs(np.diff(dc, axis=1)).mean(axis=(1, 2)))
    s["diff_hf"] = np.concatenate([[0], gd])
    dark = (centre < 0.3).astype(float)
    yy = np.arange(centre.shape[1])[None, :, None]
    xx = np.arange(centre.shape[2])[None, None, :]
    tot = dark.sum(axis=(1, 2)) + 1e-9
    cy = (dark * yy).sum(axis=(1, 2), keepdims=True) / tot[:, None, None]
    s["blob_area"] = dark.mean(axis=(1, 2))
    s["blob_cy"] = (dark * yy).sum(axis=(1, 2)) / tot / centre.shape[1]
    s["blob_cx"] = (dark * xx).sum(axis=(1, 2)) / tot / centre.shape[2]
    s["blob_h"] = (np.sqrt((dark * (yy - cy) ** 2).sum(axis=(1, 2)) / tot)
                   / centre.shape[1])
    s["bright_area"] = (centre > 0.75).astype(float).mean(axis=(1, 2))
    shifts_m, shifts_f, peaks = [], [], []
    mc = m[:, 24:72, 24:72]
    fc = f[:, 8:56, 8:56]
    for t in range(1, len(m)):
        ix, iy, pk = _phase_shift(mc[t], mc[t - 1])
        shifts_m.append(np.hypot(ix, iy))
        peaks.append(pk)
        ix, iy, _ = _phase_shift(fc[t], fc[t - 1])
        shifts_f.append(np.hypot(ix, iy))
    s["shift_mouth"] = np.concatenate([[0], shifts_m])
    s["shift_face"] = np.concatenate([[0], shifts_f])
    s["shift_diff"] = s["shift_mouth"] - s["shift_face"]
    s["phase_peak"] = np.concatenate([[peaks[0]], peaks])
    parts = [_series_stats(s[k]) for k in sorted(s.keys())]
    return np.nan_to_num(np.concatenate(parts),
                         nan=0.0, posinf=0.0, neginf=0.0)


def mouth_features(mouth, face, geom):
    """2,148-d handcrafted temporal vector, or None if unusable."""
    try:
        if mouth is None or len(mouth) < 16:
            return None
        series = _frame_series(mouth, face, geom)
        parts = [_series_stats(series[k]) for k in sorted(series.keys())]
        parts.append(_static_texture(mouth))
        parts.append(_temporal_conv_feats(mouth))
        v1 = np.nan_to_num(np.concatenate(parts),
                           nan=0.0, posinf=0.0, neginf=0.0)
        v = np.concatenate([v1, _features_v2(mouth, face)])
        if len(v) != 2148 or not np.all(np.isfinite(v)):
            return None
        return v
    except Exception:
        return None
