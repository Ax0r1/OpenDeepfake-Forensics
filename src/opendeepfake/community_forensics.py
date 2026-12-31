"""Optional CommunityForensics ViT member (MIT, operator-installed).

Park & Owens, "Community Forensics" (CVPR 2025, arXiv:2411.04125).
Official weights (OwensLab/commfor-model-384) and code are MIT
licensed; redistribution is allowed with the copyright/permission
notice retained (see docs/competition/COMMUNITYFORENSICS_NOTICE.md).
The 87 MB ONNX weights are NOT bundled in this repository: the
operator downloads them with scripts/download_checkpoints.py into
checkpoints/communityforensics/model.onnx and installs onnxruntime
(the ``cf`` extra). Without the model or onnxruntime this member is
simply absent and the video path is exactly the core head -- the
core never depends on it and no score is fabricated.

Measured 2026-12-31 on FaceForensics++ c23 dev pairs (160 videos,
2 face crops/video, max-logit pooling): CommunityForensics alone
AUC 0.652; fused 50/50 (standardised logits, dev-calibrated) with
the shipped video head dev AUC 0.684 -> 0.736. Benchmark numbers
are in benchmarks/ffpp_video_head_results.json.
"""
from __future__ import annotations
import json, math, os
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_REL = Path("communityforensics") / "model.onnx"
CONFIG_NAME = "communityforensics_fusion.json"
_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_cache = {}


def find_model():
    env = os.environ.get("ODF_CF_MODEL")
    if env == "off":
        return None
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve()
    candidates += [here.parents[2] / "checkpoints" / MODEL_REL,
                   Path.cwd() / "checkpoints" / MODEL_REL]
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_fusion_config():
    here = Path(__file__).resolve()
    for c in (here.parents[2] / "checkpoints" / CONFIG_NAME,
              Path.cwd() / "checkpoints" / CONFIG_NAME):
        if c.is_file():
            try:
                cfg = json.loads(c.read_text())
                for k in ("w_cf", "head_mu", "head_sd", "cf_mu", "cf_sd",
                          "platt_a", "platt_b"):
                    float(cfg[k])
                return cfg
            except Exception:
                return None
    return None


def _session():
    path = find_model()
    if path is None:
        return None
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
        _cache.clear()
        _cache[key] = sess
    return _cache[key]


def cf_max_logit(crops):
    """Max CommunityForensics logit over face crops, or None.

    ``crops`` are canonical 256x256 RGB uint8 face crops; at most
    two are scored (the dev protocol). Returns None when the model
    or onnxruntime is absent or inference fails.
    """
    if not crops:
        return None
    sess = _session()
    if sess is None:
        return None
    try:
        batch = []
        for crop in list(crops)[::max(1, len(crops) // 2)][:2]:
            im = Image.fromarray(np.asarray(crop, dtype=np.uint8)).resize(
                (384, 384), Image.BICUBIC)
            arr = np.asarray(im).astype(np.float32) / 255.0
            batch.append(((arr - _MEAN) / _STD).transpose(2, 0, 1))
        inp = sess.get_inputs()[0].name
        out = sess.run(None, {inp: np.stack(batch).astype(np.float32)})[0]
        return float(np.max(out))
    except Exception:
        return None


def fuse_cf(head_score, cf_logit, cfg=None):
    """Dev-calibrated 50/50 standardised-logit fusion.

    Returns the fused score, or None when no fusion config is
    shipped. ``head_score`` is the core video-head score.
    """
    if cfg is None:
        cfg = load_fusion_config()
    if cfg is None or cf_logit is None:
        return None
    p = min(max(float(head_score), 1e-6), 1 - 1e-6)
    head_logit = math.log(p / (1 - p))
    z = ((1 - cfg["w_cf"]) * (head_logit - cfg["head_mu"]) / cfg["head_sd"]
         + cfg["w_cf"] * (cf_logit - cfg["cf_mu"]) / cfg["cf_sd"])
    return 1.0 / (1.0 + math.exp(-(cfg["platt_a"] * z + cfg["platt_b"])))


def cf_mean_logit(crops):
    """Mean CommunityForensics logit over at most two crops, or None."""
    if not crops:
        return None
    sess = _session()
    if sess is None:
        return None
    try:
        batch = []
        for crop in list(crops)[:2]:
            im = Image.fromarray(np.asarray(crop, dtype=np.uint8)).resize(
                (384, 384), Image.BICUBIC)
            arr = np.asarray(im).astype(np.float32) / 255.0
            batch.append(((arr - _MEAN) / _STD).transpose(2, 0, 1))
        inp = sess.get_inputs()[0].name
        out = sess.run(None, {inp: np.stack(batch).astype(np.float32)})[0]
        return float(np.mean(out))
    except Exception:
        return None
