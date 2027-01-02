"""Optional multi-model video ensemble (operator-installed weights).

Members: shipped core video head + joint ridge head over DINOv2-Large
CLS embeddings concatenated with boundary/frequency clip features +
CLIP ViT-L/14 (OpenAI, MIT) and DINOv2-Large (Apache-2.0) embedding
ridge heads + CommunityForensics (MIT) logit. All weights are
operator-downloaded ONNX int8 exports (CLIP: Xenova/clip-vit-large-
patch14 onnx/vision_model_int8.onnx, 306,348,752 bytes; DINOv2 and
CommunityForensics as in their member modules) and are NOT bundled.
Without every member model, onnxruntime, or the ensemble checkpoint
this path is absent and the previous core/DINOv2/CF fusion is used
exactly; no score is fabricated.

Heads were trained on FaceForensics++ c23 identity-disjoint train
pairs (48 pairs/480 videos, plus 96 further pairs/960 videos for the
CLIP/DINO heads); greedy ensemble weights and Platt calibration were
selected on 16 val pairs (160 videos, dev AUC 0.904). Measured
2026-12-31 on the untouched 200-video FF++ c23 benchmark: AUC 0.907,
EER 0.175, real-video false-flag 1/40 at 0.5, fake detection 0.631
at 0.5; per family Deepfakes 0.980, FaceSwap 0.942, Face2Face
0.908, NeuralTextures 0.798. Adding the UnivFD linear head
(UniversalFakeDetect, MIT) on the L2-normalised CLIP embedding,
blend alpha 0.15 selected on dev only, raises untouched benchmark
AUC to 0.916, real false-flag 1/40, per family Deepfakes 0.984,
FaceSwap 0.963, Face2Face 0.918, NeuralTextures 0.799; EER rose
0.175 -> 0.194 and NeuralTextures remains weakest. Not Celeb-DF
proof. Sealed Celeb-DF 60-video check: AUC 0.898 but TPR@0.5 only
0.10, rising to 0.167 after a dev-only +0.6 Platt bias shift —
separation transfers, the fake-side operating point sits low.
UnivFD was then moved from the probability blend (which compressed
scores toward ~0.35) to a standardised z-space member, weights and
Platt/bias re-selected on dev only: dev balanced acc 0.852 -> 0.871,
untouched benchmark 0.825 -> 0.853, TPR 0.70 -> 0.78, TNR
0.95 -> 0.925 (cached-embedding reconstruction, like-for-like).
Celeb-DF sealed re-run after that: AUC 0.862, TPR@0.5 0.267,
TNR 0.967 (60-video subset) — separation fell vs the probability
blend while TPR rose. A low-regularisation generalisation head
(clipdinoT100, ridge lambda=100, same FF++ train data) was then
added at weight 0.1, selected by dev + leave-one-family-out proxy
only: LOFO mean AUC 0.864 -> 0.888 (min family 0.650 -> 0.698),
dev AUC 0.916 -> 0.917, untouched benchmark AUC 0.908 -> 0.912
(cached-embedding reconstruction, like-for-like). Celeb-DF effect
is a prediction until the sealed re-run; no Celeb-DF tuning.
Diverse-signal pass 2027-01-01 (dev + leave-one-family-out greedy
selection, untouched-benchmark guardrail veto, shipped Platt
unchanged, new members centred by dev class-balanced mean; no
Celeb-DF training/tuning): SBI-style self-blend synthetic CLIP head
(weight 0.2, trained only on self-generated manipulations of FF++
train originals with augmentation-matched reals), one-class PCA64
residual on boundary/frequency features (0.2, train originals
only), augmentation-only CLIP head (0.1, JPEG/downscale/blur/noise
augmented FF++ train crops), pattern+CLIP ridge head (0.1).
Like-for-like 4-frame cached-embedding reconstruction: dev AUC
0.891 -> 0.919, EER 0.167 -> 0.125, TPR@0.5 0.782 -> 0.776,
TNR@0.5 0.839 -> 0.968; LOFO mean/worst 0.889/0.784 ->
0.913/0.809; untouched FF++ benchmark AUC 0.878 -> 0.900,
EER 0.172 -> 0.141, TPR 0.725 -> 0.744, TNR 0.925 -> 0.975,
balanced acc 0.825 -> 0.859 (NeuralTextures 0.725 -> 0.734).
Celeb-DF effect is a prediction until the sealed subset is re-run.
NeuralTextures reweight 2027-01-01 (ensemble weights only, shipped Platt unchanged, weight sum fixed; greedy 0.05 transfers, max 4 moves, selected on FF++ dev + leave-one-family-out only, benchmark measurement only, no Celeb-DF training/tuning): cf 0.1->0.2, clipT100 0.1->0.0, augClip100 0.1->0.15, clipdinoT100 0.1->0.05, dinoT3000 0.1->0.15, ocFeatResid 0.2->0.15. Like-for-like 4-frame reconstruction: dev AUC 0.919->0.929, dev NeuralTextures 0.817->0.838 (other dev families within 0.003), proper retrain-LOFO mean/NeuralTextures 0.801/0.674->0.834/0.717, project-style LOFO mean/NeuralTextures 0.913/0.809->0.922/0.823; untouched benchmark AUC 0.900->0.902, NeuralTextures 0.734->0.743 (still weakest), Face2Face 0.903->0.912, FaceSwap 0.963->0.954, but operating point regresses: balanced acc 0.859->0.834 (TNR 0.975->0.925, TPR 0.744 unchanged), EER 0.141->0.150. Celeb-DF effect is a prediction until the sealed re-run. Evidence: `nt_reweight_2027_01_01` in `checkpoints/video_ensemble.json` and `benchmarks/video_ensemble_results.json`.
Inner-texture member texInnerReenact100 (weight 0.05) then moved
the reconstruction benchmark AUC 0.9019 -> 0.9047, NeuralTextures
0.743 -> 0.759, balanced acc 0.834 -> 0.838 (dev AUC 0.9299).
Mouth-temporal members (mouth_temporal.py, checkpoint
checkpoints/mouth_temporal.json, weights 0.30/0.10, Candidate B
pair chosen over single-member Candidate A under the
NeuralTextures >= 0.90 target) add dense mouth-crop temporal
kernel scores in z-space when OpenCV/YuNet/CLIP are present;
absent, the ensemble score is exactly unchanged. Shipped form is
a 768-support subset-of-regressors int8/zlib/base64 text
approximation of the exact 1,728-support kernel members.
Reconstruction: dev AUC 0.9299 -> 0.9522, NeuralTextures
0.837 -> 0.914; untouched benchmark AUC 0.9047 -> 0.9470,
NeuralTextures 0.759 -> 0.899, balanced acc 0.838 -> 0.856, no
family regression. No Celeb-DF training/tuning.
Runtime here ~2.5 s/video per backbone member (2 crops);
the UnivFD head is a 768-d dot product, negligible added time.
"""
from __future__ import annotations
import json, math, os
from pathlib import Path

import numpy as np
from PIL import Image

CONFIG_NAME = "video_ensemble.json"
CLIP_REL = Path("clip") / "vision_model_int8.onnx"
_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_cache = {}


def find_clip_model():
    env = os.environ.get("ODF_CLIP_MODEL")
    if env == "off":
        return None
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve()
    candidates += [here.parents[2] / "checkpoints" / CLIP_REL,
                   Path.cwd() / "checkpoints" / CLIP_REL]
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_ensemble_config():
    if os.environ.get("ODF_VIDEO_ENSEMBLE") == "off":
        return None
    here = Path(__file__).resolve()
    for c in (here.parents[2] / "checkpoints" / CONFIG_NAME,
              Path.cwd() / "checkpoints" / CONFIG_NAME):
        if c.is_file():
            try:
                cfg = json.loads(c.read_text())
                for k in ("weights", "member_dev_stats", "heads",
                          "platt_a", "platt_b"):
                    cfg[k]
                return cfg
            except Exception:
                return None
    return None


def _session(path):
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _cache:
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(path), sess_options=so,
                providers=["CPUExecutionProvider"])
        except Exception:
            return None
        _cache[key] = sess
    return _cache[key]


def _embeddings_pair(path, crops, mean, std):
    """Per-crop embeddings (n, dim) for the first 2 crops, or None."""
    sess = _session(path)
    if sess is None or not crops:
        return None
    try:
        batch = []
        for crop in list(crops)[:2]:
            im = Image.fromarray(np.asarray(crop, dtype=np.uint8)).resize(
                (224, 224), Image.BICUBIC)
            arr = np.asarray(im).astype(np.float32) / 255.0
            batch.append(((arr - mean) / std).transpose(2, 0, 1))
        inp = sess.get_inputs()[0].name
        out = sess.run(None, {inp: np.stack(batch).astype(np.float32)})[0]
        emb = out[:, 0] if out.ndim == 3 else out
        return np.asarray(emb, dtype=np.float64)
    except Exception:
        return None


def _embeddings(path, crops, mean, std):
    pair = _embeddings_pair(path, crops, mean, std)
    return None if pair is None else pair.mean(0)


def _head(cfg, name, vec):
    h = cfg["heads"][name]
    mu = np.asarray(h["mu"], dtype=np.float64)
    sd = np.maximum(np.asarray(h["sd"], dtype=np.float64), 1e-9)
    coef = np.asarray(h["coef"], dtype=np.float64)
    if vec is None or len(vec) != len(coef):
        return None
    return float(((vec - mu) / sd) @ coef)


def ensemble_score(crops, core_z, feat_vec, cf_logit, cfg=None,
                   video_path=None, mouth_contrib=None):
    """Dev-calibrated ensemble probability, or None if any member absent.

    ``crops`` are canonical 256x256 RGB uint8 face crops (2 scored);
    ``core_z`` is the core video-head logit; ``feat_vec`` is the
    1035-d boundary/frequency clip vector (mean|std|max of the 345-d
    per-frame head features); ``cf_logit`` is the mean
    CommunityForensics logit over the same crops. ``video_path``
    enables the optional mouth-temporal members (bounded dense
    mouth extraction; see mouth_temporal.py): when they cannot
    score they are absent and the result is exactly the ensemble
    score without them. ``mouth_contrib`` injects a precomputed
    mouth z-space contribution (tests / cached features).
    """
    prob, _info = ensemble_score_detailed(
        crops, core_z, feat_vec, cf_logit, cfg=cfg,
        video_path=video_path, mouth_contrib=mouth_contrib)
    return prob


def ensemble_score_detailed(crops, core_z, feat_vec, cf_logit, cfg=None,
                            video_path=None, mouth_contrib=None):
    """(probability, info); info["mouth_temporal"] is APPLIED/ABSENT."""
    info = {"mouth_temporal": "ABSENT"}
    if cfg is None:
        cfg = load_ensemble_config()
    if cfg is None or not crops or core_z is None or cf_logit is None:
        return None, info
    try:
        from .dinov2_member import find_model as _dino_model
        clip_path = find_clip_model()
        dino_path = _dino_model()
        if clip_path is None or dino_path is None:
            return None, info
        clip_emb = _embeddings(clip_path, crops, _MEAN, _STD)
        dino_emb = _embeddings(
            dino_path, crops,
            np.array([0.485, 0.456, 0.406], dtype=np.float32),
            np.array([0.229, 0.224, 0.225], dtype=np.float32))
        if clip_emb is None or dino_emb is None or feat_vec is None:
            return None, info
        concat = np.concatenate([clip_emb, dino_emb])
        feat_arr = np.asarray(feat_vec, float)
        inputs = {
            "clip": clip_emb,
            "dino": dino_emb,
            "concat": concat,
            "joint": np.concatenate([dino_emb, feat_arr]),
            "feat": feat_arr,
            "featclip": np.concatenate([feat_arr, clip_emb]),
        }
        scores = {"core": float(core_z), "cf": float(cf_logit)}
        by_dim = {len(v): v for v in inputs.values()}
        for name, head in cfg.get("heads", {}).items():
            vec = inputs.get(head.get("input"))
            if vec is None:
                vec = by_dim.get(len(head.get("coef", [])))
            if vec is not None:
                scores[name] = _head(cfg, name, vec)
        oc = cfg.get("oc_feat")
        if oc:
            mu = np.asarray(oc["mu"], dtype=np.float64)
            basis = np.asarray(oc["basis"], dtype=np.float64)
            if len(mu) == len(feat_arr) and basis.ndim == 2 \
                    and basis.shape[1] == len(feat_arr):
                centred = feat_arr - mu
                resid = centred - (basis @ centred) @ basis
                scores["ocFeatResid"] = float(np.linalg.norm(resid))
        univfd = cfg.get("univfd")
        univ_logit = None
        if univfd:
            coef = np.asarray(univfd["coef"], dtype=np.float64)
            if len(coef) == len(clip_emb):
                norm = float(np.linalg.norm(clip_emb))
                if norm > 0:
                    univ_logit = float((clip_emb / norm) @ coef
                                       + univfd["bias"])
        if "univfd" in cfg["weights"]:
            # Standardised z-space member (dev-selected 2026-12-31).
            # The earlier probability blend compressed every score
            # toward the UnivFD probability (~0.35 for both classes),
            # dragging the operating point down cross-dataset.
            if univ_logit is None:
                return None, info
            scores["univfd"] = univ_logit
        if any(scores.get(name) is None for name in cfg["weights"]):
            return None, info
        z = 0.0
        for name, w in cfg["weights"].items():
            st = cfg["member_dev_stats"][name]
            z += w * (scores[name] - st["mu"]) / st["sd"]
        contrib = mouth_contrib
        if contrib is None and video_path is not None:
            contrib = _mouth_contribution(video_path, clip_path)
        if contrib is not None and np.isfinite(contrib):
            z += float(contrib)
            info["mouth_temporal"] = "APPLIED"
            info["mouth_contribution_z"] = round(float(contrib), 4)
        prob = 1.0 / (1.0 + math.exp(
            -(cfg["platt_a"] * z + cfg["platt_b"])))
        if univfd and "univfd" not in cfg["weights"] \
                and univ_logit is not None:
            alpha = float(univfd["alpha_dev_selected"])
            prob = ((1.0 - alpha) * prob + alpha
                    / (1.0 + math.exp(-univ_logit)))
        return prob, info
    except Exception:
        return None, info


def _mouth_contribution(video_path, clip_path):
    """Mouth-temporal z contribution, or None when members absent.

    Bounded dense mouth extraction + handcrafted temporal features
    + mean CLIP embedding of the first/last mouth crops (the
    training protocol). Any missing piece (OpenCV, YuNet, CLIP,
    checkpoint, face coverage) leaves the ensemble unchanged.
    """
    try:
        from .mouth_temporal import (extract_mouth_crops, load_mouth_config,
                                     mouth_contribution, mouth_features,
                                     tight_mouth_crops)
        cfg = load_mouth_config()
        if cfg is None or clip_path is None:
            return None
        extracted = extract_mouth_crops(video_path)
        if extracted is None:
            return None
        mouth, face, geom = extracted
        hc = mouth_features(mouth, face, geom)
        if hc is None:
            return None
        pair = _embeddings_pair(clip_path, [mouth[0], mouth[-1]],
                                _MEAN, _STD)
        if pair is None or pair.shape != (2, 768):
            return None
        tight_feat = None
        tight_members = cfg.get("tight_members") or (
            [cfg["tight_member"]] if cfg.get("tight_member") else [])
        if tight_members:
            tight_feat = {}
            for tight_cfg in tight_members:
                tight = tight_mouth_crops(
                    mouth, float(tight_cfg.get("crop_frac", 0.75)))
                if tight is not None:
                    feat = mouth_features(tight, face, geom)
                    if feat is not None:
                        tight_feat[tight_cfg["name"]] = feat
            if len(tight_feat) != len(tight_members):
                tight_feat = None
        return mouth_contribution(cfg, hc, pair.mean(0), pair,
                                  tight_feat=tight_feat)
    except Exception:
        return None
