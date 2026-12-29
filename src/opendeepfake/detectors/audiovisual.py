"""Audio-visual consistency: correlation between audio energy envelope and
visual motion energy across lags. Mismatch is an anomaly indicator only --
dubbing, editing and recording delay cause it legitimately."""
from __future__ import annotations
import subprocess, tempfile
from pathlib import Path
from ..common import ModuleResult, clamp, sigmoid
from .audio import features as audio_features
from .video import extract_frames

def analyze_av(path) -> ModuleResult:
    try:
        import numpy as np
        from PIL import Image
        af = audio_features(path)
        envelope = af["_envelope"]  # 10ms hop
        with tempfile.TemporaryDirectory(prefix="odf-av-") as td:
            frames = extract_frames(path, td, fps=10.0, max_frames=600)
            if len(frames) < 10:
                raise RuntimeError("too few frames for AV analysis")
            grays = [np.asarray(Image.open(f).convert("L").resize((64, 64))).astype("float64")
                     for f in frames]
        motion = np.array([np.abs(grays[i+1] - grays[i]).mean() for i in range(len(grays) - 1)])
        # Audio envelope at 10 Hz to match motion series.
        per = 10
        n = min(len(motion), len(envelope) // per)
        if n < 10:
            raise RuntimeError("audio/video too short to align")
        audio10 = envelope[:n * per].reshape(n, per).mean(axis=1)
        motion = motion[:n]
        def corr(a, b):
            if a.std() == 0 or b.std() == 0:
                return 0.0
            return float(np.corrcoef(a, b)[0, 1])
        lags = {}
        for lag in range(-5, 6):  # +-0.5s
            if lag >= 0:
                lags[lag] = corr(audio10[lag:], motion[:n - lag]) if n - lag > 5 else 0.0
            else:
                lags[lag] = corr(audio10[:n + lag], motion[-lag:]) if n + lag > 5 else 0.0
        best_lag = max(lags, key=lambda k: lags[k])
        best = lags[best_lag]
        # Low best correlation = synchronization anomaly evidence.
        score = sigmoid(2.2 * (0.25 - best))
        evidence = {"best_correlation": round(best, 4), "best_lag_s": best_lag / 10.0,
                    "lag_correlations": {str(k / 10.0): round(v, 4) for k, v in lags.items()},
                    "samples_10hz": int(n),
                    "interpretation": "synchronization anomaly indicator only; not proof of manipulation"}
        return ModuleResult("audio_visual", True, score, clamp(0.3 + 0.5 * clamp(n / 300.0)),
            evidence,
            ["Dubbing, editing, off-camera speech and recording delay cause mismatch.",
             "Motion energy is a proxy for lip movement, not a SyncNet model."],
            "envelope-motion-correlation-v1")
    except Exception as e:
        return ModuleResult("audio_visual", False, None, 0.0, {"error": str(e)},
                            ["AV analysis unavailable (needs audio + video streams)"],
                            "envelope-motion-correlation-v1")
