"""Optional DINOv2-Large member (Apache-2.0, operator-installed).

Backbone: facebook/dinov2-large (Oquab et al., DINOv2), Apache-2.0.
ONNX int8 export: onnx-community/dinov2-large onnx/model_int8.onnx
(311,580,425 bytes, sha256
148c5b2d1b4c4313641561be3e32697a501b4ff760784076ca78344488b534eb).
Weights are NOT bundled: the operator downloads them into
checkpoints/dinov2/model_int8.onnx and installs onnxruntime.
Without the model or onnxruntime this member is simply absent and
the video path is exactly the core head -- the core never depends
on it and no score is fabricated. Licence notice:
docs/competition/DINOV2_NOTICE.md.

A ridge linear head over mean CLS embeddings (2 face crops/video)
was trained on FaceForensics++ c23 official train pairs (480
videos); ridge lambda, fusion weight and calibration were selected
on val pairs (160 videos). Measured 2026-12-31 on the untouched
200-video FF++ c23 benchmark: member alone AUC 0.713, fused with
the core video head (w=0.6) AUC 0.773, real-video false-flag
5/40. Core alone 0.655; previous optional CommunityForensics
fusion 0.703. Not Celeb-DF proof.
"""
from __future__ import annotations
import json, math, os
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_REL = Path("dinov2") / "model_int8.onnx"
CONFIG_NAME = "dinov2_fusion.json"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_cache = {}


def find_model():
    env = os.environ.get("ODF_DINOV2_MODEL")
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


def load_config():
    here = Path(__file__).resolve()
    for c in (here.parents[2] / "checkpoints" / CONFIG_NAME,
              Path.cwd() / "checkpoints" / CONFIG_NAME):
        if c.is_file():
            try:
                cfg = json.loads(c.read_text())
                for k in ("w_member", "head_mu", "head_sd", "mem_mu",
                          "mem_sd", "platt_a", "platt_b"):
                    float(cfg[k])
                if len(cfg["head_w"]) != 1024:
                    return None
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


def dinov2_head_score(crops, cfg=None):
    """Ridge-head raw score over mean CLS embedding, or None.

    ``crops`` are canonical 256x256 RGB uint8 face crops; at most
    two are scored (the dev protocol). Returns None when the model,
    config or onnxruntime is absent or inference fails.
    """
    if not crops:
        return None
    if cfg is None:
        cfg = load_config()
    sess = _session()
    if cfg is None or sess is None:
        return None
    try:
        batch = []
        for crop in list(crops)[:2]:
            im = Image.fromarray(np.asarray(crop, dtype=np.uint8)).resize(
                (224, 224), Image.BICUBIC)
            arr = np.asarray(im).astype(np.float32) / 255.0
            batch.append(((arr - _MEAN) / _STD).transpose(2, 0, 1))
        inp = sess.get_inputs()[0].name
        out = sess.run(None, {inp: np.stack(batch).astype(np.float32)})[0]
        emb = out[:, 0].mean(0) if out.ndim == 3 else out.mean(0)
        mu = np.asarray(cfg["emb_mu"], dtype=np.float64)
        sd = np.asarray(cfg["emb_sd"], dtype=np.float64)
        w = np.asarray(cfg["head_w"], dtype=np.float64)
        return float(((emb - mu) / sd) @ w)
    except Exception:
        return None


def fuse_dinov2(head_score, member_score, cfg=None):
    """Dev-calibrated standardised-logit fusion (w_member=0.6)."""
    if cfg is None:
        cfg = load_config()
    if cfg is None or member_score is None:
        return None
    p = min(max(float(head_score), 1e-6), 1 - 1e-6)
    head_logit = math.log(p / (1 - p))
    z = ((1 - cfg["w_member"]) * (head_logit - cfg["head_mu"]) / cfg["head_sd"]
         + cfg["w_member"] * (member_score - cfg["mem_mu"]) / cfg["mem_sd"])
    return 1.0 / (1.0 + math.exp(-(cfg["platt_a"] * z + cfg["platt_b"])))
