#!/usr/bin/env python3
"""Refit AV calibration for the v2 abs-diff channel (2027-01-01).

Same constructed protocol as scripts/video_quick.py av_calibration
(8 clips, mouth-ROI darkening synced to speech bursts, genuine vs
time-shifted 0.24/0.40/-0.24 s, silence trimmed identically), scored
through opendeepfake.av_sync_v2. Writes
checkpoints/av_calibration_v2.json. Calibrates offset detection
only; not real speech, not deepfake proof.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    import numpy as np
    from PIL import Image

    from opendeepfake.av_sync_channel import mouth_motion_series, shift_audio
    from opendeepfake.av_sync_v2 import (analyze_series_v2,
                                        calibration_records_v2,
                                        fit_calibration)
    from video_quick import load_sample

    rng = np.random.default_rng(20261230)
    sr, fps, dur = 16000, 25, 4.0
    sample = load_sample()
    face = next(s["rgb"] for s in sample if s["stratum"] == "frll_real")
    clips = []
    for k in range(8):
        env = np.zeros(int(dur * fps))
        t = 0.3
        while t < dur - 0.4:
            length = rng.uniform(0.15, 0.45)
            i0, i1 = int(t * fps), int((t + length) * fps)
            env[i0:i1] = (rng.uniform(0.5, 1.0)
                          * np.hanning(max(i1 - i0, 2))[:i1 - i0])
            t += length + rng.uniform(0.1, 0.35)
        audio = np.zeros(int(dur * sr))
        for i, e in enumerate(env):
            seg = slice(int(i * sr / fps), int((i + 1) * sr / fps))
            tt = np.arange(seg.stop - seg.start) / sr
            audio[seg] = (e * 0.5 * np.sin(2 * np.pi * (140 + 40 * k) * tt)
                          * rng.normal(1, 0.05, len(tt)))
        gray = []
        base = np.asarray(Image.fromarray(face).convert("L")
                          .resize((128, 128))).astype(np.float64)
        for e in env:
            fr = base.copy()
            fr[78:105, 45:83] *= (1 - 0.55 * e)
            gray.append(fr + rng.normal(0, 1.5, fr.shape))
        motion = mouth_motion_series(gray)
        clips.append((audio, sr, motion, fps))

    records = calibration_records_v2(clips, shifts_s=(0.24, 0.40, -0.24))
    calib = fit_calibration(records)
    audio, _, motion, _ = clips[0]
    recovery = {}
    for shift in (0.0, 0.12, 0.24, 0.40, -0.24):
        r = analyze_series_v2(
            shift_audio(audio, sr, shift), sr, motion, fps,
            calibration=calib if calib.get("status") == "FITTED" else None)
        recovery[str(shift)] = {"verdict": r["evidence"]["verdict"],
                                "offset_s": r["evidence"]["offset_s"],
                                "score": r["score"]}
    pad = np.concatenate([np.zeros(int(0.8 * sr)), audio])
    motion_pad = np.concatenate([np.zeros(int(0.8 * fps)), motion])
    r = analyze_series_v2(
        pad, sr, motion_pad, fps,
        calibration=calib if calib.get("status") == "FITTED" else None)
    out = {
        **calib,
        "channel": "av-sync-absdiff-envelope-correlation-v2",
        "provenance": "Constructed clips in scripts/calibrate_av_v2.py "
                      "(same generator/protocol as scripts/video_quick.py "
                      "av_calibration): mouth-ROI darkening synced to "
                      "speech-burst audio, genuine vs time-shifted "
                      "(0.24/0.40/-0.24 s), silence trimmed identically, "
                      "scored through the v2 abs-diff channel.",
        "offset_recovery_clip0": recovery,
        "leading_silence_0.8s": {"verdict": r["evidence"]["verdict"],
                                 "offset_s": r["evidence"]["offset_s"],
                                 "score": r["score"]},
        "limits": "Constructed mouth-motion/audio clips; calibrates "
                  "offset detection only. Not real speech, not deepfake "
                  "proof; real-clip calibration still requires licensed "
                  "AV data.",
    }
    path = ROOT / "checkpoints" / "av_calibration_v2.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
