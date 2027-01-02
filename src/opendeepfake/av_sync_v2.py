"""Derivative-matched AV synchronisation channel (v2, 2027-01-01).

The shipped DSP channel (``av_sync_channel.analyze_series``)
correlates the audio energy *level* envelope with the mouth-motion
series, but the product motion series
(``av_sync_channel.mouth_motion_series``) is a mean absolute frame
difference -- a derivative magnitude, not an openness level.
Correlating level against derivative magnitude gives a broad,
shift-tolerant peak. This v2 channel correlates
``|diff(smoothed audio envelope)|`` (onset/offset energy) against
the smoothed motion series, matching derivative to derivative.

Guarded synthetic evidence (``benchmarks/strengthening_2027_01_01.json``;
constructed syllable-burst clips, genuine vs |shift| >= 0.16 s,
three seeds, frame-difference motion semantics as in the product):
AUC 0.874-0.876 -> 0.974-0.982, EER 0.228-0.246 -> 0.059-0.086,
offset MAE 0.082-0.084 s -> 0.060-0.062 s, at an inconclusive rate
of ~0.10 (was ~0.01; the calibrated inconclusive band, not the
gate). The same change also improved level-semantics motion
(AUC 0.940-0.947 -> 0.960-0.978). Spectral-flux and signed-diff
variants were worse and are not used. This is constructed-clip
offset evidence only -- not real speech, not deepfake proof; the
calibration (``checkpoints/av_calibration_v2.json``) is refit on
the same constructed genuine-vs-time-shifted protocol as v1 and
real-clip calibration still requires licensed AV data.

Everything else -- silence trimming applied identically to both
streams, lag search, gates, inconclusive band, evidence schema --
is reused unchanged from ``av_sync_channel``.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from .av_sync_channel import (METHOD_DSP,
                              MIN_VOICED_DURATION_S, MIN_VOICED_FRACTION,
                              _evidence_dict, audio_envelope,
                              fit_calibration, lag_correlation_curve,
                              score_from_curve, shift_audio,
                              silence_trim_bounds)

METHOD_DSP_V2 = "av-sync-absdiff-envelope-correlation-v2"


def load_av_calibration_v2():
    """Constructed-clip v2 calibration; None when absent/disabled."""
    env = os.environ.get("ODF_AV_CALIBRATION_V2")
    if env == "off":
        return None
    here = Path(__file__).resolve()
    candidates = [Path(env)] if env else [
        here.parents[2] / "checkpoints" / "av_calibration_v2.json",
        Path.cwd() / "checkpoints" / "av_calibration_v2.json"]
    for c in candidates:
        if c.is_file():
            try:
                cal = json.loads(c.read_text())
                if cal.get("status") != "FITTED":
                    return None
                float(cal["platt_a"])
                float(cal["platt_b"])
                return cal
            except Exception:
                return None
    return None


def _smooth(v):
    return np.convolve(v, np.ones(3) / 3.0, mode="same") if v.size >= 3 else v


def analyze_series_v2(audio, sample_rate, motion, fps, max_lag_s=0.6,
                      calibration=None):
    """DSP v2 channel from raw audio + a mouth-motion series at ``fps``.

    Same contract and evidence schema as
    ``av_sync_channel.analyze_series``; only the audio series fed to
    the lag correlation changes (absolute envelope derivative).
    """
    trim = silence_trim_bounds(audio, sample_rate)
    motion = np.asarray(motion, dtype=np.float64)
    extra = {"silence_trim": trim.to_dict(), "fps": fps,
             "backend": "dsp_absdiff_envelope_correlation"}
    limits = ["Mouth-motion/envelope-derivative correlation is a "
              "heuristic proxy, not a trained SyncNet."]
    if trim.status != "OK":
        return _evidence_dict(
            method=METHOD_DSP_V2, verdict="INCONCLUSIVE", score=None,
            confidence=0.0, offset_s=0.0, prominence=0.0,
            extra={**extra, "inconclusive_reason": f"audio {trim.status}"},
            limitations=limits)
    f0 = int(math.floor(trim.start_s * fps))
    f1 = int(math.ceil(trim.end_s * fps))
    env = audio_envelope(audio, sample_rate, fps)[f0:f1]
    mot = motion[f0:f1]
    extra["analysed_duration_s"] = round(min(env.size, mot.size) / fps, 3)
    if (trim.trimmed_duration_s < MIN_VOICED_DURATION_S
            or trim.voiced_fraction < MIN_VOICED_FRACTION
            or min(env.size, mot.size) < int(1.0 * fps)):
        return _evidence_dict(
            method=METHOD_DSP_V2, verdict="INCONCLUSIVE", score=None,
            confidence=0.1, offset_s=0.0, prominence=0.0,
            extra={**extra, "inconclusive_reason":
                   "too little voiced speech after silence trimming"},
            limitations=limits)
    env_d = np.abs(np.diff(_smooth(env),
                           prepend=env[0] if env.size else 0.0))
    lags, curve = lag_correlation_curve(env_d, _smooth(mot),
                                        int(round(max_lag_s * fps)))
    return score_from_curve(lags, curve, fps, method=METHOD_DSP,
                            min_best=0.16, min_prominence=0.12,
                            calibration=calibration,
                            extra=extra, limitations=limits) | {
        "method": METHOD_DSP_V2}


def calibration_records_v2(clips, shifts_s=(0.24, 0.40, -0.24)):
    """Genuine-vs-time-shifted records under the v2 channel.

    Same protocol as ``av_sync_channel.calibration_records``; the
    raw scores differ, so v1 calibration must never be reused here.
    """
    records = []
    for audio, sr, motion, fps in clips:
        base = analyze_series_v2(audio, sr, motion, fps)
        records.append({"raw_score": base["score"], "label": 0,
                        "offset_s": base["evidence"]["offset_s"]})
        for shift in shifts_s:
            r = analyze_series_v2(shift_audio(audio, sr, shift), sr,
                                  motion, fps)
            records.append({"raw_score": r["score"], "label": 1,
                            "offset_s": r["evidence"]["offset_s"],
                            "applied_shift_s": shift})
    return records


__all__ = ["METHOD_DSP_V2", "analyze_series_v2", "calibration_records_v2",
           "fit_calibration", "load_av_calibration_v2"]
