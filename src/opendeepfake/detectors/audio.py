"""Audio forensics: decode (ffmpeg for non-WAV), VAD segmentation,
spectral flatness/centroid, mel-filterbank statistics, pitch-track jitter,
silence structure. Real DSP evidence; AASIST/RawNet2/wav2vec adapters in
models.py require operator-supplied licensed weights."""
from __future__ import annotations
import math, subprocess, tempfile, wave
from pathlib import Path
from ..common import ModuleResult, clamp, sigmoid

def decode_wav(path):
    """Return (samples float64 mono in [-1,1], sample_rate)."""
    import numpy as np
    p = Path(path)
    tmp = None
    src = p
    if p.suffix.lower() != ".wav":
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p),
                            "-ac", "1", "-ar", "16000", tmp.name],
                           capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg decode failed: {r.stderr[:300]}")
        src = Path(tmp.name)
    try:
        with wave.open(str(src)) as w:
            sr, n, ch, sw = w.getframerate(), w.getnframes(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(n)
        dtype = {1: "uint8", 2: "int16", 4: "int32"}.get(sw)
        if dtype is None:
            raise RuntimeError(f"unsupported sample width {sw}")
        x = np.frombuffer(raw, dtype=dtype).astype("float64")
        if sw == 1:
            x = (x - 128) / 128.0
        else:
            x = x / float(2 ** (8 * sw - 1))
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        return x, sr
    finally:
        if tmp:
            Path(tmp.name).unlink(missing_ok=True)

def _frames(x, sr, win=0.025, hop=0.010):
    import numpy as np
    W, H = int(sr * win), int(sr * hop)
    if len(x) < W:
        return np.zeros((0, W))
    idx = np.arange(0, len(x) - W + 1, H)
    return np.stack([x[i:i+W] for i in idx]) * np.hanning(W)

def features(path):
    import numpy as np
    x, sr = decode_wav(path)
    dur = len(x) / sr if sr else 0
    fr = _frames(x, sr)
    if len(fr) == 0:
        raise RuntimeError("audio too short")
    energy = (fr ** 2).mean(axis=1)
    thresh = max(energy.max() * 0.02, 1e-8)
    voiced = energy > thresh
    spec = np.abs(np.fft.rfft(fr, axis=1)) + 1e-12
    freqs = np.fft.rfftfreq(fr.shape[1], 1 / sr)
    flatness = np.exp(np.log(spec).mean(axis=1)) / spec.mean(axis=1)
    centroid = (spec * freqs).sum(axis=1) / spec.sum(axis=1)
    # Mel filterbank (26 bands) log-energy statistics = MFCC-style front end.
    def mel(f): return 2595 * math.log10(1 + f / 700)
    def inv(m): return 700 * (10 ** (m / 2595) - 1)
    pts = [inv(m) for m in np.linspace(mel(20), mel(sr / 2), 28)]
    mel_e = []
    for i in range(26):
        lo, ce, hi = pts[i], pts[i+1], pts[i+2]
        wgt = np.clip(np.minimum((freqs - lo) / max(ce - lo, 1), (hi - freqs) / max(hi - ce, 1)), 0, 1)
        mel_e.append(np.log((spec ** 2) @ wgt + 1e-12))
    mel_e = np.array(mel_e).T
    mel_delta_std = float(np.diff(mel_e, axis=0).std()) if len(mel_e) > 1 else 0.0
    # Pitch via autocorrelation on voiced frames; jitter of successive F0.
    f0 = []
    for frame, v in zip(fr[::5], voiced[::5]):
        if not v:
            continue
        ac = np.correlate(frame, frame, "full")[len(frame)-1:]
        lo, hi = int(sr / 400), int(sr / 60)
        if hi < len(ac) and ac[lo:hi].max() > 0.3 * ac[0]:
            f0.append(sr / (lo + int(np.argmax(ac[lo:hi]))))
    f0 = np.array(f0)
    jitter = float(np.abs(np.diff(f0)).mean() / (f0.mean() + 1e-9)) if len(f0) > 3 else 0.0
    # Segment scores (1s windows) for suspicious-interval reporting.
    seg = []
    per = max(1, int(1.0 / 0.010))
    for s in range(0, len(fr), per):
        chunk = flatness[s:s+per]
        if len(chunk):
            seg.append({"start_s": round(s * 0.010, 2),
                        "spectral_flatness": round(float(chunk.mean()), 4),
                        "voiced_ratio": round(float(voiced[s:s+per].mean()), 3)})
    return {"duration_s": round(dur, 3), "sample_rate": sr,
            "voiced_ratio": float(voiced.mean()),
            "spectral_flatness_mean": float(flatness[voiced].mean()) if voiced.any() else float(flatness.mean()),
            "spectral_flatness_std": float(flatness.std()),
            "centroid_mean_hz": float(centroid[voiced].mean()) if voiced.any() else float(centroid.mean()),
            "centroid_cv": float(centroid.std() / (centroid.mean() + 1e-9)),
            "mel_delta_std": mel_delta_std, "pitch_jitter": jitter,
            "pitch_frames": int(len(f0)), "rms": float(np.sqrt((x ** 2).mean())),
            "segments": seg, "_envelope": np.sqrt(energy), "_sr": sr}

def analyze_audio(path) -> ModuleResult:
    try:
        f = features(path)
    except Exception as e:
        return ModuleResult("audio", False, None, 0.0, {"error": str(e)},
                            ["audio could not be decoded"], "dsp-forensics-v1")
    # Synthetic speech often shows over-smooth spectral dynamics and very
    # regular pitch; natural speech varies. Bounded transparent terms.
    z = -1.6
    z += 1.6 * clamp((0.55 - f["mel_delta_std"]) / 0.55)
    z += 1.2 * clamp((0.03 - f["pitch_jitter"]) / 0.03) if f["pitch_frames"] > 10 else 0
    z += 1.0 * clamp((f["spectral_flatness_mean"] - 0.25) / 0.4)
    z += 0.8 * clamp((0.25 - f["centroid_cv"]) / 0.25)
    score = sigmoid(z)
    conf = clamp(0.3 + 0.6 * clamp(f["duration_s"] / 10.0)) * clamp(f["voiced_ratio"] + 0.3)
    evidence = {k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in f.items() if not k.startswith("_")}
    suspicious = [s for s in f["segments"] if s["spectral_flatness"] > 0.45 and s["voiced_ratio"] > 0.3]
    evidence["suspicious_intervals"] = suspicious
    evidence["dsp_heuristic_score"] = round(score, 4)
    # Trained LFCC + extra + phys MLP ensembles plus one-class
    # bona-fide phys member, when its checkpoint is present. Falls back to the
    # heuristic above; never fabricates.
    try:
        from ..audio_lfcc import (extra_pooled, lfcc_pooled, load_checkpoint,
                                   phys_pooled, predict)
        ck = load_checkpoint()
        if ck is not None:
            x, sr = decode_wav(path)
            pred = predict(ck, lfcc_pooled(x, sr), f,
                           extra=extra_pooled(x, sr) if ck.get("extra") else None,
                           phys=phys_pooled(x, sr) if (ck.get("phys") or ck.get("phys_oc")) else None)
            evidence["trained_model"] = {
                "name": ck.get("model"),
                "lfcc_mlp_score": round(pred["lfcc_mlp_score"], 4),
                "member_score_std": round(pred["member_score_std"], 4),
                "extra_mlp_score": (round(pred["extra_mlp_score"], 4)
                                    if pred.get("extra_mlp_score") is not None else None),
                "phys_mlp_score": (round(pred["phys_mlp_score"], 4)
                                   if pred.get("phys_mlp_score") is not None else None),
                # Raw one-class bona-fide score (higher = spoof-like);
                # unbounded, not a probability.
                "phys_oc_score": (round(pred["phys_oc_score"], 4)
                                  if pred.get("phys_oc_score") is not None else None),
                "extra_logreg_score": (round(pred["extra_logreg_score"], 4)
                                       if pred.get("extra_logreg_score") is not None else None),
                "dsp_logreg_score": (round(pred["dsp_logreg_score"], 4)
                                     if pred["dsp_logreg_score"] is not None else None),
                "fused_calibrated_score": round(pred["score"], 4),
                "dev_threshold": ck.get("dev_threshold"),
                "eval_metrics_subsample": ck.get("eval_metrics"),
            }
            return ModuleResult(
                "audio", True, pred["score"], conf, evidence,
                ["Trained LFCC + CQCC-like extra + phys front-end MLP ensembles "
                 "plus a one-class bona-fide phys member (PCA64 + diagonal GMM), "
                 "equal standardised-weight fusion (ASVspoof 2019 LA, English "
                 "TTS/VC); not AASIST/RawNet2/wav2vec and not proof. "
                 "See docs/competition/BENCHMARK_RESULTS.md for measured error.",
                 "Language, accent, codec and recording environment affect this score."],
                "lfcc+extra+phys-mlp+phys-oc-gmm ensemble (trained, ASVspoof 2019 LA)",
                evidence_kind="trained_model", operational_classifier=True)
    except Exception as e:  # noqa: BLE001 - heuristic fallback, reported
        evidence["trained_model_error"] = type(e).__name__
    return ModuleResult("audio", True, score, conf, evidence,
        ["DSP heuristic evidence, not a pretrained AASIST/RawNet2/wav2vec model.",
         "Language, accent, codec and recording environment affect these statistics."],
        "dsp-forensics-v1 (spectral/mel/pitch)")
