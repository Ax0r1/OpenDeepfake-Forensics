"""Audio-visual synchronisation evidence channel (our own implementation).

Measures lip/audio *synchronisation*, not fakeness. A perfectly dubbed or
lip-synced fake can score as in-sync; a genuine clip with dubbing, editing
delay or off-camera speech can score as out-of-sync. The output is therefore
one evidence channel with an explicit INCONCLUSIVE band, never a verdict.

Two backends feed the same scoring core:
  1. DSP backend (always available, numpy only): correlation between the
     audio energy envelope and mouth-region motion energy over a lag search.
     This is a heuristic proxy, NOT a trained SyncNet.
  2. Trained backend (optional): any operator-supplied model that returns a
     per-lag embedding-distance curve (SyncNet-style LSE-D). No weights are
     downloaded or bundled here. Without a checkpoint the channel reports
     CHECKPOINT_MISSING honestly and falls back to the DSP backend only if
     the caller asks for it.

Sign convention: offset_frames > 0 means the AUDIO is delayed relative to
the video (audio[t] matches motion[t - offset]).

No third-party SyncNet code is used or copied. If an operator supplies
pretrained SyncNet weights they obtained themselves, attribution belongs in
the product notices: Chung & Zisserman, "Out of time: automated lip sync in
the wild", ACCV 2016; Oxford VGG model page states research use under a
Creative Commons Attribution licence (verify current terms before any
non-research use or redistribution).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

METHOD_DSP = "av-sync-envelope-correlation-v1"
METHOD_TRAINED = "av-sync-trained-distance-curve-v1"

# Design constants (not learned, not benchmark-derived). Tolerance reflects
# that small AV offsets occur in genuine recordings (codecs, capture delay);
# it is a chosen operating point to be replaced by calibration on licensed
# real-vs-shifted data (see fit_calibration).
OFFSET_TOLERANCE_S = 0.12
MIN_VOICED_DURATION_S = 1.5
MIN_VOICED_FRACTION = 0.12
MIN_PROMINENCE_CORR = 0.15   # best-lag corr minus median corr (DSP backend)
MIN_BEST_CORR = 0.20
INCONCLUSIVE_P_BAND = (0.35, 0.65)  # calibrated probability band


def load_av_calibration():
    """Constructed-clip calibration (checkpoints/av_calibration.json).

    Fitted by scripts/video_quick.py on constructed mouth-motion/audio
    clips, genuine vs time-shifted. Calibrates offset detection only,
    not deepfake detection; real-clip recalibration still required.
    Returns None when absent/disabled/invalid.
    """
    env = os.environ.get("ODF_AV_CALIBRATION")
    if env == "off":
        return None
    here = Path(__file__).resolve()
    candidates = [Path(env)] if env else [
        here.parents[2] / "checkpoints" / "av_calibration.json",
        Path.cwd() / "checkpoints" / "av_calibration.json"]
    for c in candidates:
        if c.is_file():
            try:
                cal = json.loads(c.read_text())
                if cal.get("status") != "FITTED":
                    return None
                float(cal["platt_a"]); float(cal["platt_b"])
                return cal
            except Exception:
                return None
    return None


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, float(x)))))


# --------------------------------------------------------------------------
# Silence trimming (FakeAVCeleb-style evaluation guard)
# --------------------------------------------------------------------------
@dataclass
class SilenceTrim:
    start_sample: int
    end_sample: int          # exclusive
    sample_rate: int
    voiced_fraction: float   # fraction of frames above threshold, whole clip
    leading_silence_s: float
    trailing_silence_s: float
    status: str              # "OK" | "ALL_SILENCE" | "TOO_SHORT"

    @property
    def start_s(self):
        return self.start_sample / self.sample_rate

    @property
    def end_s(self):
        return self.end_sample / self.sample_rate

    @property
    def trimmed_duration_s(self):
        return max(0, self.end_sample - self.start_sample) / self.sample_rate

    def to_dict(self):
        d = asdict(self)
        d.update(start_s=round(self.start_s, 4), end_s=round(self.end_s, 4),
                 trimmed_duration_s=round(self.trimmed_duration_s, 4))
        return d


def silence_trim_bounds(audio, sample_rate, frame_ms=10.0, threshold_db=-40.0,
                        pad_ms=100.0):
    """Find leading/trailing silence bounds from frame RMS.

    Threshold is relative to the loudest frame (dB), so it targets the
    digital/near silence padded onto clips (the FakeAVCeleb shortcut: fake
    clips with long leading silence are trivially separable by duration /
    silence alone). It is not a speech-activity detector for noisy audio.
    """
    x = np.asarray(audio, dtype=np.float64).ravel()
    sr = int(sample_rate)
    if x.size == 0 or sr <= 0:
        return SilenceTrim(0, 0, max(sr, 1), 0.0, 0.0, 0.0, "TOO_SHORT")
    hop = max(1, int(sr * frame_ms / 1000.0))
    n_frames = int(math.ceil(x.size / hop))
    padded = np.pad(x, (0, n_frames * hop - x.size))
    rms = np.sqrt(np.mean(padded.reshape(n_frames, hop) ** 2, axis=1) + 1e-18)
    peak = float(rms.max())
    if peak <= 1e-9:
        return SilenceTrim(0, 0, sr, 0.0, x.size / sr, 0.0, "ALL_SILENCE")
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    voiced = rms >= thresh
    if not voiced.any():
        return SilenceTrim(0, 0, sr, 0.0, x.size / sr, 0.0, "ALL_SILENCE")
    first = int(np.argmax(voiced))
    last = int(n_frames - 1 - np.argmax(voiced[::-1]))
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, first * hop - pad)
    end = min(x.size, (last + 1) * hop + pad)
    return SilenceTrim(
        start_sample=start, end_sample=end, sample_rate=sr,
        voiced_fraction=round(float(voiced.mean()), 4),
        leading_silence_s=round(first * hop / sr, 4),
        trailing_silence_s=round(max(0, x.size - (last + 1) * hop) / sr, 4),
        status="OK")


def trim_av_pair(audio, sample_rate, n_video_frames, fps, **kw):
    """Trim bounds applied IDENTICALLY to audio and video.

    Returns (trim, frame_start, frame_end_exclusive). Trimming the two
    streams independently would destroy the very offset being measured and
    can manufacture or hide asynchrony; evaluation code must use this.
    """
    trim = silence_trim_bounds(audio, sample_rate, **kw)
    f_start = int(math.floor(trim.start_s * fps))
    f_end = int(math.ceil(trim.end_s * fps))
    return trim, max(0, f_start), min(int(n_video_frames), max(f_start, f_end))


def shift_audio(audio, sample_rate, shift_s):
    """Delay (shift_s>0) or advance audio with zero padding, never wrap.

    Wrap-around (np.roll) would leak the clip end into the start and can
    create spurious sync; zero padding matches an editing delay. Used to
    build real-vs-time-shifted calibration pairs from genuine clips.
    """
    x = np.asarray(audio)
    n = int(round(shift_s * sample_rate))
    if n == 0:
        return x.copy()
    out = np.zeros_like(x)
    if n > 0:
        if n < x.size:
            out[n:] = x[:-n]
    else:
        if -n < x.size:
            out[:n] = x[-n:]
    return out


# --------------------------------------------------------------------------
# Series extraction (DSP backend)
# --------------------------------------------------------------------------
def audio_envelope(audio, sample_rate, fps):
    """RMS energy per video-frame interval."""
    x = np.asarray(audio, dtype=np.float64).ravel()
    per = max(1, int(round(sample_rate / fps)))
    n = x.size // per
    if n == 0:
        return np.zeros(0)
    return np.sqrt(np.mean(x[:n * per].reshape(n, per) ** 2, axis=1) + 1e-12)


def mouth_motion_series(gray_frames, roi=(0.30, 0.55, 0.70, 0.90)):
    """Mean absolute frame difference inside a relative mouth ROI.

    roi=(x0,y0,x1,y1) relative coordinates. Default matches the existing
    detectors/audiovisual.py lower-central crop; a face-tracked mouth crop
    should replace it when available (pass roi=(0,0,1,1) for pre-cropped
    mouth tracks). Series length = len(frames)-1, aligned to frame i+1.
    """
    frames = [np.asarray(f, dtype=np.float64) for f in gray_frames]
    if len(frames) < 2:
        return np.zeros(0)
    h, w = frames[0].shape[:2]
    x0, y0, x1, y1 = roi
    crops = [f[int(h * y0):max(int(h * y0) + 1, int(h * y1)),
               int(w * x0):max(int(w * x0) + 1, int(w * x1))] for f in frames]
    return np.array([np.abs(crops[i + 1] - crops[i]).mean()
                     for i in range(len(crops) - 1)])


def _corr(a, b):
    if a.size < 8 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def lag_correlation_curve(envelope, motion, max_lag_frames):
    """Correlation at each lag. Positive lag = audio delayed (see header)."""
    env = np.asarray(envelope, dtype=np.float64)
    mot = np.asarray(motion, dtype=np.float64)
    n = min(env.size, mot.size)
    env, mot = env[:n], mot[:n]
    lags = list(range(-int(max_lag_frames), int(max_lag_frames) + 1))
    curve = []
    for lag in lags:
        if lag >= 0:
            curve.append(_corr(env[lag:], mot[:n - lag]) if n - lag > 8 else 0.0)
        else:
            curve.append(_corr(env[:n + lag], mot[-lag:]) if n + lag > 8 else 0.0)
    return lags, curve


# --------------------------------------------------------------------------
# Scoring core (shared by DSP and trained backends)
# --------------------------------------------------------------------------
def _peak(lags, similarities):
    """Best lag, sub-frame parabolic offset, prominence over median."""
    sims = np.asarray(similarities, dtype=np.float64)
    i = int(np.argmax(sims))
    offset = float(lags[i])
    if 0 < i < sims.size - 1:
        denom = sims[i - 1] - 2 * sims[i] + sims[i + 1]
        if denom != 0:
            offset += _clamp(0.5 * (sims[i - 1] - sims[i + 1]) / denom, -1, 1)
    prominence = float(sims[i] - np.median(sims))
    return offset, float(sims[i]), prominence


def _evidence_dict(*, method, verdict, score, confidence, offset_s,
                   prominence, extra, limitations):
    return {
        "module": "audio_visual",
        "available": True,
        "score": None if score is None else round(_clamp(score), 4),
        "confidence": round(_clamp(confidence), 4),
        "method": method,
        "evidence_kind": "diagnostic_signal",
        "operational_classifier": False,
        "evidence": {
            "verdict": verdict,  # IN_SYNC | OUT_OF_SYNC | INCONCLUSIVE
            "offset_s": round(float(offset_s), 4),
            "offset_direction": ("audio_delayed" if offset_s > 0.02 else
                                 "audio_advanced" if offset_s < -0.02 else
                                 "aligned"),
            "peak_prominence": round(float(prominence), 4),
            "interpretation": ("synchronisation evidence only; measures "
                               "lip/audio alignment, not fakeness"),
            **extra,
        },
        "limitations": limitations,
    }


_BASE_LIMITS = [
    "Dubbing, editing, off-camera speech and recording delay cause mismatch in genuine media.",
    "A well lip-synced fake can appear in-sync; sync alone never proves authenticity or manipulation.",
]


def score_from_curve(lags, similarities, fps, *, method, zero_similarity=None,
                     min_prominence=MIN_PROMINENCE_CORR,
                     min_best=None, calibration=None, extra=None,
                     limitations=None):
    """Offset/confidence scoring with an inconclusive band.

    similarities: higher = more in sync at that lag (correlation for DSP,
    negative distance for a trained backend). `calibration`, when given, is
    the dict from fit_calibration(); its probability band then decides
    INCONCLUSIVE. Without calibration the score is an uncalibrated design
    mapping and confidence is capped accordingly.
    """
    extra = dict(extra or {})
    limitations = list(limitations or []) + _BASE_LIMITS
    offset_frames, best, prominence = _peak(lags, similarities)
    offset_s = offset_frames / float(fps)
    if zero_similarity is None and 0 in list(lags):
        zero_similarity = float(similarities[list(lags).index(0)])
    extra.update(best_similarity=round(best, 4),
                 zero_lag_similarity=None if zero_similarity is None
                 else round(float(zero_similarity), 4),
                 lag_search_frames=[int(min(lags)), int(max(lags))],
                 calibration_status=("CALIBRATED_REAL_VS_SHIFTED"
                                     if calibration else "UNCALIBRATED"))
    # Gates: weak/flat peak = we cannot tell, do not accuse.
    if prominence < min_prominence or (min_best is not None and best < min_best):
        return _evidence_dict(
            method=method, verdict="INCONCLUSIVE", score=None,
            confidence=0.15, offset_s=offset_s, prominence=prominence,
            extra={**extra, "inconclusive_reason":
                   "flat sync curve: no reliable alignment peak "
                   "(off-camera speech, noise, or unrelated audio)"},
            limitations=limitations)
    offset_component = _sigmoid((abs(offset_s) - OFFSET_TOLERANCE_S) / 0.06)
    if zero_similarity is not None and method == METHOD_DSP:
        zero_quality = _clamp((float(zero_similarity) - 0.10) / 0.50)
        raw = _clamp(0.65 * offset_component + 0.35 * (1.0 - zero_quality))
    else:
        # Trained backend without an absolute distance calibration: offset
        # only, capped -- a large offset with a sharp peak is the evidence.
        raw = _clamp(0.85 * offset_component)
    prom_factor = _clamp(prominence / (3.0 * min_prominence)) if min_prominence else 0.5
    confidence = _clamp(0.25 + 0.55 * prom_factor) if calibration else \
        _clamp(0.20 + 0.40 * prom_factor)
    if method == METHOD_DSP:
        # A sharp but weak peak (unrelated/dubbed speech can produce one)
        # must not carry full confidence.
        confidence *= _clamp((best - 0.10) / 0.40, 0.30, 1.0)
    if calibration:
        p = _sigmoid(calibration["platt_a"] * raw + calibration["platt_b"])
        extra["calibrated_p_shifted"] = round(p, 4)
        lo, hi = calibration.get("inconclusive_band", INCONCLUSIVE_P_BAND)
        if lo <= p <= hi:
            return _evidence_dict(
                method=method, verdict="INCONCLUSIVE", score=None,
                confidence=confidence * 0.6, offset_s=offset_s,
                prominence=prominence,
                extra={**extra, "inconclusive_reason":
                       "calibrated probability inside inconclusive band"},
                limitations=limitations)
        score = p
    else:
        score = raw
        limitations.append("Score mapping is uncalibrated until fitted on "
                           "licensed real-vs-time-shifted clips.")
    verdict = "OUT_OF_SYNC" if abs(offset_s) > OFFSET_TOLERANCE_S else "IN_SYNC"
    return _evidence_dict(method=method, verdict=verdict, score=score,
                          confidence=confidence, offset_s=offset_s,
                          prominence=prominence, extra=extra,
                          limitations=limitations)


def analyze_series(audio, sample_rate, motion, fps, max_lag_s=0.6,
                   calibration=None):
    """DSP channel from raw audio + a mouth-motion series at `fps`.

    Silence is trimmed from BOTH streams by the same time bounds before
    scoring, so padded silence neither inflates correlation nor leaks a
    duration shortcut.
    """
    trim = silence_trim_bounds(audio, sample_rate)
    motion = np.asarray(motion, dtype=np.float64)
    extra = {"silence_trim": trim.to_dict(), "fps": fps,
             "backend": "dsp_envelope_correlation"}
    limits = ["Mouth-motion/envelope correlation is a heuristic proxy, "
              "not a trained SyncNet."]
    if trim.status != "OK":
        return _evidence_dict(
            method=METHOD_DSP, verdict="INCONCLUSIVE", score=None,
            confidence=0.0, offset_s=0.0, prominence=0.0,
            extra={**extra, "inconclusive_reason": f"audio {trim.status}"},
            limitations=limits)
    f0 = int(math.floor(trim.start_s * fps))
    f1 = int(math.ceil(trim.end_s * fps))
    env_full = audio_envelope(audio, sample_rate, fps)
    env = env_full[f0:f1]
    mot = motion[f0:f1]
    voiced_duration = trim.trimmed_duration_s * max(trim.voiced_fraction, 0.0) \
        if trim.voiced_fraction else trim.trimmed_duration_s
    extra["analysed_duration_s"] = round(min(env.size, mot.size) / fps, 3)
    if (trim.trimmed_duration_s < MIN_VOICED_DURATION_S
            or trim.voiced_fraction < MIN_VOICED_FRACTION
            or min(env.size, mot.size) < int(1.0 * fps)):
        return _evidence_dict(
            method=METHOD_DSP, verdict="INCONCLUSIVE", score=None,
            confidence=0.1, offset_s=0.0, prominence=0.0,
            extra={**extra, "inconclusive_reason":
                   "too little voiced speech after silence trimming"},
            limitations=limits)
    # Light smoothing (3-frame) suppresses frame jitter in both series.
    def smooth(v):
        return np.convolve(v, np.ones(3) / 3.0, mode="same") if v.size >= 3 else v
    lags, curve = lag_correlation_curve(smooth(env), smooth(mot),
                                        int(round(max_lag_s * fps)))
    return score_from_curve(lags, curve, fps, method=METHOD_DSP,
                            min_best=MIN_BEST_CORR, calibration=calibration,
                            extra=extra, limitations=limits)


def analyze_distance_curve(lags_frames, distances, fps, calibration=None,
                           min_prominence=None):
    """Trained-backend channel from a per-lag embedding-distance curve.

    distances: lower = more in sync (SyncNet-style LSE-D). The absolute
    distance scale is model-specific, so without a calibration fitted for
    that exact checkpoint only offset + relative prominence are scored and
    the score is capped (see score_from_curve). min_prominence must come
    from that calibration; the default is deliberately conservative.
    """
    dists = np.asarray(distances, dtype=np.float64)
    if dists.size < 5 or len(lags_frames) != dists.size:
        return _evidence_dict(
            method=METHOD_TRAINED, verdict="INCONCLUSIVE", score=None,
            confidence=0.0, offset_s=0.0, prominence=0.0,
            extra={"backend": "trained_distance_curve",
                   "inconclusive_reason": "distance curve too short"},
            limitations=["Trained sync backend returned no usable curve."])
    if min_prominence is None:
        min_prominence = (calibration or {}).get("min_prominence_distance", 1.0)
    result = score_from_curve(
        list(lags_frames), (-dists).tolist(), fps, method=METHOD_TRAINED,
        min_prominence=float(min_prominence), calibration=calibration,
        extra={"backend": "trained_distance_curve",
               "min_distance": round(float(dists.min()), 4),
               "median_distance": round(float(np.median(dists)), 4)},
        limitations=["Trained sync model measures alignment, not fakeness; "
                     "absolute distance thresholds are checkpoint-specific."])
    return result


# --------------------------------------------------------------------------
# Calibration: genuine clips vs their own time-shifted versions
# --------------------------------------------------------------------------
def _auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0
               for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def fit_calibration(records):
    """Fit Platt mapping raw-score -> P(time-shifted) + inconclusive band.

    records: iterable of {"raw_score": float|None, "label": 0 genuine /
    1 time-shifted}. Inconclusive (None) records are counted, not fitted.
    This calibrates OFFSET detection only; it says nothing about deepfake
    accuracy, which needs labelled manipulated media.
    """
    rows = [(float(r["raw_score"]), int(r["label"])) for r in records
            if r.get("raw_score") is not None]
    n_inconclusive = sum(1 for r in records if r.get("raw_score") is None)
    if len({y for _, y in rows}) < 2 or len(rows) < 10:
        return {"status": "INSUFFICIENT_CALIBRATION_DATA", "n": len(rows),
                "n_inconclusive": n_inconclusive}
    a, b = 1.0, 0.0
    for _ in range(800):
        ga = gb = 0.0
        for s, y in rows:
            p = _sigmoid(a * s + b)
            ga += (p - y) * s
            gb += (p - y)
        a -= 0.5 * ga / len(rows)
        b -= 0.5 * gb / len(rows)
    scores = [s for s, _ in rows]
    labels = [y for _, y in rows]
    return {"status": "FITTED", "platt_a": round(a, 6), "platt_b": round(b, 6),
            "inconclusive_band": list(INCONCLUSIVE_P_BAND),
            "auc_raw_score": None if _auc(scores, labels) is None
            else round(_auc(scores, labels), 4),
            "n": len(rows), "n_inconclusive": n_inconclusive,
            "calibrates": "genuine vs time-shifted audio (offset detection), "
                          "NOT deepfake detection"}


def calibration_records(clips, shifts_s=(0.24, 0.40, -0.24)):
    """Build calibration records from genuine clips.

    clips: iterable of (audio, sample_rate, motion, fps). Each clip yields
    one genuine record and one per shift. Silence trimming happens inside
    analyze_series, identically for genuine and shifted versions.
    """
    records = []
    for audio, sr, motion, fps in clips:
        base = analyze_series(audio, sr, motion, fps)
        records.append({"raw_score": base["score"], "label": 0,
                        "offset_s": base["evidence"]["offset_s"]})
        for shift in shifts_s:
            r = analyze_series(shift_audio(audio, sr, shift), sr, motion, fps)
            records.append({"raw_score": r["score"], "label": 1,
                            "offset_s": r["evidence"]["offset_s"],
                            "applied_shift_s": shift})
    return records


# --------------------------------------------------------------------------
# Optional trained backend: operator-supplied checkpoint only
# --------------------------------------------------------------------------
def syncnet_status(checkpoint_path=None):
    """Honest availability state. Never downloads anything."""
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        return {"status": "CHECKPOINT_MISSING",
                "checkpoint": checkpoint_path,
                "note": "No trained sync checkpoint supplied. DSP envelope "
                        "channel remains available; trained SyncNet-style "
                        "evidence is NOT VERIFIED. Weights are not bundled: "
                        "Oxford VGG states research use under CC "
                        "Attribution; operator must obtain and licence-check "
                        "any weights themselves."}
    h = hashlib.sha256()
    with open(checkpoint_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    try:
        import torch  # noqa: F401
        torch_ok = True
    except ImportError:
        torch_ok = False
    return {"status": "READY_UNVERIFIED" if torch_ok else "TORCH_MISSING",
            "checkpoint": checkpoint_path,
            "size_bytes": os.path.getsize(checkpoint_path),
            "sha256": h.hexdigest(), "torch_available": torch_ok,
            "note": "Checkpoint present but not validated against labelled "
                    "AV data; calibrate before trusting absolute scores."}


class TorchScriptDistanceBackend:
    """Wrapper for an operator-supplied TorchScript sync model.

    Contract (our interface, to be honoured by the checkpoint exporter):
        model(mouth: float32 [N,5,3,H,W], mel: float32 [N,1,80,16])
            -> float32 [N] embedding distance per window (lower = in sync)
    The caller builds windows at each lag and passes the resulting curve to
    analyze_distance_curve(). This class only loads/calls the model; it
    contains no SyncNet architecture code and downloads nothing.
    """

    def __init__(self, checkpoint_path):
        self.status = syncnet_status(checkpoint_path)
        self._model = None
        if self.status["status"] == "READY_UNVERIFIED":
            import torch
            self._model = torch.jit.load(checkpoint_path,
                                         map_location="cpu").eval()

    @property
    def available(self):
        return self._model is not None

    def distances(self, mouth_windows, mel_windows):
        if not self.available:
            raise RuntimeError(f"trained sync backend unavailable: "
                               f"{self.status['status']}")
        import torch
        with torch.no_grad():
            out = self._model(torch.as_tensor(mouth_windows, dtype=torch.float32),
                              torch.as_tensor(mel_windows, dtype=torch.float32))
        return [float(v) for v in out.reshape(-1).tolist()]
