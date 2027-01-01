"""Audio-visual synchronisation evidence channel.

Measures lip/audio synchronisation, not fakeness: dubbed genuine
media and off-camera speech can score OUT_OF_SYNC, and a well
lip-synced fake can score IN_SYNC. The DSP backend (mouth-motion /
audio-envelope lag correlation at 25 fps, silence trimmed from both
streams by the same time bounds) is a heuristic proxy, not a trained
SyncNet; no SyncNet weights are bundled or downloaded (the Oxford
model is research-use under CC Attribution). An operator-supplied
checkpoint is reported honestly in evidence (``trained_sync``,
CHECKPOINT_MISSING when absent) and is never implied to have run.

INCONCLUSIVE results carry ``score=None``: fusion excludes them from
evidence, so an inconclusive sync channel never counts against the
clip. See ``opendeepfake.av_sync_channel`` for the scoring core,
calibration utilities and limits.
"""
from __future__ import annotations
import os, tempfile
from ..av_sync_channel import mouth_motion_series, syncnet_status
from ..av_sync_v2 import (METHOD_DSP_V2, analyze_series_v2,
                          load_av_calibration_v2)
from ..common import ModuleResult
from .audio import decode_wav
from .video import extract_frames

FPS = 25.0
MAX_FRAMES = 1500  # 60 s analysed window at 25 fps


def analyze_av(path) -> ModuleResult:
    try:
        import numpy as np
        from PIL import Image
        samples, sr = decode_wav(path)
        with tempfile.TemporaryDirectory(prefix="odf-av-") as td:
            frames = extract_frames(path, td, fps=FPS, max_frames=MAX_FRAMES)
            if len(frames) < 10:
                raise RuntimeError("too few frames for AV analysis")
            grays = []
            for f in frames:
                with Image.open(f) as im:
                    grays.append(np.asarray(im.convert("L")).astype("float64"))
        # Default ROI is the lower-central mouth region; motion[i]
        # aligns to frame i after prepending one zero.
        motion = mouth_motion_series(grays)
        motion = np.concatenate([[0.0], motion])
        # v2 derivative-matched channel (abs-diff envelope vs
        # frame-difference motion); see av_sync_v2 for evidence.
        r = analyze_series_v2(samples, sr, motion, fps=FPS,
                              calibration=load_av_calibration_v2())
        evidence = dict(r["evidence"])
        evidence["trained_sync"] = syncnet_status(
            os.environ.get("OPENDEEPFAKE_SYNCNET_CHECKPOINT"))
        evidence["frames_analysed"] = int(len(grays))
        evidence["lip_roi"] = "lower-central crop x[0.3,0.7] y[0.55,0.9]"
        return ModuleResult("audio_visual", r["available"], r["score"],
                            r["confidence"], evidence, r["limitations"],
                            r["method"],
                            evidence_kind="diagnostic_signal",
                            operational_classifier=False)
    except Exception as e:
        return ModuleResult("audio_visual", False, None, 0.0,
                            {"error": str(e),
                             "trained_sync": syncnet_status(
                                 os.environ.get(
                                     "OPENDEEPFAKE_SYNCNET_CHECKPOINT"))},
                            ["AV analysis unavailable (needs audio + video streams)"],
                            METHOD_DSP_V2)
