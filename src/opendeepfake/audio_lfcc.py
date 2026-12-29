"""Trained LFCC neural audio model (NumPy MLP ensemble + DSP-logreg fusion).

Front end: linear-frequency cepstral coefficients (LFCC) -- 64 linear
triangular filters over 0-8 kHz, log energies, DCT to 20 coefficients,
plus delta and delta-delta; utterance pooling (mean/std over voiced
frames, band-energy statistics, cepstral percentiles) gives a 224-d
vector. An ensemble of small MLPs (trained in
``scripts/train_audio_lfcc.py`` on ASVspoof 2019 LA, ODC-By 1.0) scores
that vector; its logit is fused with the 9-feature DSP logistic
regression logit using leave-one-attack-out stacking weights, then
Platt-calibrated on the official dev partition.

This is a genuinely trained classifier, but a small one: it is not
AASIST/RawNet2/wav2vec, was trained on English TTS/VC spoofing data,
and its measured accuracy is reported in
``docs/competition/BENCHMARK_RESULTS.md``. Scores are evidence
indicators, never proof.
"""
from __future__ import annotations
import base64, json, math, os
from pathlib import Path

FEATURE_DIM = 224
CHECKPOINT_NAME = "audio_lfcc_mlp_asvspoof2019.json"
_cache: dict = {}


def _resample(x, sr, target=16000):
    import numpy as np
    if sr == target:
        return x
    n = max(1, int(round(len(x) * target / sr)))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


def lfcc_pooled(x, sr=16000):
    """224-d pooled LFCC feature vector for mono float samples in [-1, 1]."""
    import numpy as np
    x = _resample(np.asarray(x, dtype=np.float64), int(sr))
    if len(x) == 0:
        raise ValueError("empty audio")
    x = np.append(x[0], x[1:] - 0.97 * x[:-1])  # pre-emphasis
    W, H = 400, 160  # 25 ms window, 10 ms hop at 16 kHz
    if len(x) < W:
        x = np.pad(x, (0, W - len(x)))
    idx = np.arange(0, len(x) - W + 1, H)
    fr = np.stack([x[i:i + W] for i in idx]) * np.hanning(W)
    spec = np.abs(np.fft.rfft(fr, n=512, axis=1)) ** 2
    freqs = np.fft.rfftfreq(512, 1 / 16000)
    nf = 64
    pts = np.linspace(0, 8000, nf + 2)
    fb = np.zeros((nf, len(freqs)))
    for i in range(nf):
        lo, ce, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / max(ce - lo, 1),
                                   (hi - freqs) / max(hi - ce, 1)), 0, 1)
    loge = np.log(spec @ fb.T + 1e-12)
    k = np.arange(20)[:, None]
    n = np.arange(nf)[None, :]
    dct = np.cos(np.pi * k * (2 * n + 1) / (2 * nf)) * math.sqrt(2 / nf)
    dct[0] *= 1 / math.sqrt(2)
    cep = loge @ dct.T

    def delta(c):
        d = np.zeros_like(c)
        if len(c) > 2:
            d[1:-1] = (c[2:] - c[:-2]) / 2
            d[0] = c[1] - c[0]
            d[-1] = c[-1] - c[-2]
        return d

    d1, d2 = delta(cep), delta(delta(cep))
    energy = np.log((fr ** 2).mean(axis=1) + 1e-12)
    thr = max(energy.max() - 3.0, np.percentile(energy, 40))
    m = energy >= thr
    if m.sum() < 10:
        m = np.ones(len(energy), bool)
    feats = []
    for c in (cep, d1, d2):
        v = c[m]
        feats += [v.mean(0), v.std(0)]
    lb = loge[m][:, ::2]
    feats += [lb.mean(0), lb.std(0)]
    feats += [np.percentile(cep[m], 10, axis=0), np.percentile(cep[m], 90, axis=0)]
    out = np.concatenate(feats).astype(np.float64)
    assert out.shape == (FEATURE_DIM,), out.shape
    return out


def _decode_b64_f16(s, shape):
    import numpy as np
    return np.frombuffer(base64.b64decode(s), dtype="<f2").astype(np.float64).reshape(shape)


def find_checkpoint():
    env = os.environ.get("ODF_AUDIO_CHECKPOINT")
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve()
    candidates += [here.parents[2] / "checkpoints" / CHECKPOINT_NAME,
                   Path.cwd() / "checkpoints" / CHECKPOINT_NAME]
    for c in candidates:
        if c.is_file():
            return c
    return None


def load_checkpoint(path=None):
    """Return parsed checkpoint dict or None (never fabricates weights)."""
    p = Path(path) if path else find_checkpoint()
    if p is None or not p.is_file():
        return None
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _cache:
        ck = json.loads(p.read_text())
        if ck.get("feature_dim") != FEATURE_DIM or not ck.get("members"):
            return None
        _cache.clear()
        _cache[key] = ck
    return _cache[key]


def predict(ck, pooled, dsp_features=None):
    """Score one utterance. Returns component + fused calibrated score."""
    import numpy as np
    x = np.clip((np.asarray(pooled, dtype=np.float64) - np.array(ck["mu"]))
                / np.array(ck["sd"]), -6, 6)
    member_scores = []
    for mem in ck["members"]:
        W1 = _decode_b64_f16(mem["W1_b64_f16"], mem["W1_shape"])
        W2 = _decode_b64_f16(mem["W2_b64_f16"], mem["W2_shape"])
        h = np.maximum(0, x @ W1 + np.array(mem["b1"]))
        z = float(h @ W2.ravel() + mem["b2"][0])
        member_scores.append(1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z)))))
    mlp = float(np.mean(member_scores))
    logit_mlp = math.log(min(max(mlp, 1e-6), 1 - 1e-6) / (1 - min(max(mlp, 1e-6), 1 - 1e-6)))
    dsp_z = None
    if dsp_features is not None and ck.get("dsp"):
        d = ck["dsp"]
        xd = np.array([float(dsp_features[k]) for k in d["features"]])
        xd = np.clip((xd - np.array(d["mu"])) / np.array(d["sd"]), -6, 6)
        dsp_z = float(xd @ np.array(d["w"]) + d["b"])
    fus = ck.get("fusion", {"w_mlp": 1.0, "w_dsp": 0.0, "bias": 0.0})
    z = fus["w_mlp"] * logit_mlp + fus["bias"]
    if dsp_z is not None:
        z += fus["w_dsp"] * dsp_z
    platt = ck.get("platt", {"a": 1.0, "b": 0.0})
    score = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, platt["a"] * z + platt["b"]))))
    return {"score": score, "lfcc_mlp_score": mlp,
            "member_score_std": float(np.std(member_scores)),
            "dsp_logreg_score": (1.0 / (1.0 + math.exp(-dsp_z))) if dsp_z is not None else None,
            "fused_logit": z}
