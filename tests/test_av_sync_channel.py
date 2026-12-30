"""AV sync channel tests (constructed clips only; not deepfake accuracy).

Run: python3 -m pytest tests/test_av_sync_channel.py -q
(or python3 -m unittest discover -s tests -p test_av_sync_channel.py;
the module also runs its test_* functions directly.)
"""
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opendeepfake.av_sync_channel import (  # noqa: E402
    analyze_distance_curve, analyze_series, fit_calibration, shift_audio,
    silence_trim_bounds, syncnet_status, trim_av_pair)

SR, FPS, DUR = 16000, 25, 5.0


def make_clip(seed):
    """Synthetic syllable-burst audio + motion series from same envelope.

    Constructed fixture: aligned-vs-shifted separation is expected by
    construction and is NOT deepfake accuracy.
    """
    rng = np.random.default_rng(seed)
    n_frames = int(DUR * FPS)
    env = np.zeros(n_frames)
    t = 0
    while t < n_frames - 10:
        burst = rng.integers(4, 10)          # 160-400 ms syllable
        gap = rng.integers(2, 8)
        env[t:t + burst] = rng.uniform(0.5, 1.0) * np.hanning(burst + 2)[1:-1]
        t += burst + gap
    tt = np.arange(int(DUR * SR)) / SR
    carrier = 0.6 * np.sin(2 * np.pi * 140 * tt) + 0.3 * rng.standard_normal(tt.size)
    env_audio = np.repeat(env, SR // FPS)[:tt.size]
    audio = (carrier * env_audio).astype(np.float64)
    motion = np.clip(env + rng.normal(0, 0.05, n_frames), 0, None)
    return audio, motion


def test_offset_sign_and_recovery():
    audio, motion = make_clip(3)
    r = analyze_series(shift_audio(audio, SR, 0.24), SR, motion, FPS)
    assert r["evidence"]["verdict"] == "OUT_OF_SYNC"
    assert abs(r["evidence"]["offset_s"] - 0.24) < 0.08  # audio delayed => +
    r = analyze_series(shift_audio(audio, SR, -0.24), SR, motion, FPS)
    assert r["evidence"]["offset_s"] < -0.16


def test_aligned_scores_low():
    audio, motion = make_clip(4)
    r = analyze_series(audio, SR, motion, FPS)
    assert r["evidence"]["verdict"] == "IN_SYNC" and r["score"] < 0.35


def test_silence_trim_bounds_and_pair():
    audio, _ = make_clip(5)
    padded = np.concatenate([np.zeros(int(1.5 * SR)), audio,
                             np.zeros(int(1.0 * SR))])
    trim = silence_trim_bounds(padded, SR)
    assert trim.status == "OK" and abs(trim.leading_silence_s - 1.5) < 0.15
    own_trailing = silence_trim_bounds(audio, SR).trailing_silence_s
    assert abs(trim.trailing_silence_s - (1.0 + own_trailing)) < 0.15
    trim2, f0, f1 = trim_av_pair(padded, SR, int(7.5 * FPS), FPS)
    # Same time bounds for video: frame window starts at the audio bound.
    assert abs(f0 / FPS - trim2.start_s) < 1.0 / FPS
    assert silence_trim_bounds(np.zeros(SR), SR).status == "ALL_SILENCE"


def test_silence_padded_aligned_stays_in_sync():
    audio, motion = make_clip(6)
    a2 = np.concatenate([np.zeros(int(1.5 * SR)), audio])
    m2 = np.concatenate([np.zeros(int(1.5 * FPS)), motion])
    r = analyze_series(a2, SR, m2, FPS)
    assert r["evidence"]["verdict"] == "IN_SYNC"
    assert r["evidence"]["silence_trim"]["leading_silence_s"] > 1.3


def test_flat_curve_is_inconclusive_not_accusation():
    lags = list(range(-15, 16))
    r = analyze_distance_curve(lags, [5.0] * 31, fps=25)
    assert r["evidence"]["verdict"] == "INCONCLUSIVE" and r["score"] is None


def test_distance_curve_offset():
    lags = list(range(-15, 16))
    dists = [5.0 + 0.4 * abs(l - 6) for l in lags]  # min at +6 frames
    r = analyze_distance_curve(lags, dists, fps=25)
    assert abs(r["evidence"]["offset_s"] - 0.24) < 0.04
    assert r["evidence"]["verdict"] == "OUT_OF_SYNC" and r["score"] <= 0.85


def test_checkpoint_missing_honest():
    s = syncnet_status("/nonexistent/syncnet.pt")
    assert s["status"] == "CHECKPOINT_MISSING"


def test_calibration_counts_inconclusive():
    recs = ([{"raw_score": 0.1, "label": 0}] * 10
            + [{"raw_score": 0.9, "label": 1}] * 10
            + [{"raw_score": None, "label": 1}] * 3)
    cal = fit_calibration(recs)
    assert cal["status"] == "FITTED" and cal["n_inconclusive"] == 3
    assert cal["auc_raw_score"] == 1.0


def test_score_none_consumers_tolerate_inconclusive():
    """Fusion/service/dashboard/reporting must not assume a float score."""
    from opendeepfake.common import ModuleResult
    from opendeepfake.fusion import fuse
    from opendeepfake.reporting import report_lines
    av = ModuleResult("audio_visual", True, None, 0.15,
                      {"verdict": "INCONCLUSIVE"}, ["limit"],
                      "av-sync-envelope-correlation-v1").to_dict()
    assert av["score"] is None
    modules = {"audio": {"available": True, "score": 0.9, "confidence": 0.8,
                         "method": "trained", "evidence": {}},
               "audio_visual": av}
    fused = fuse(modules)
    # Inconclusive AV is excluded, never counted against the clip.
    assert fused["modules_used"] == ["audio"]
    assert "audio_visual" in fused["unavailable_modules"]
    assert fused["score"] == 0.9
    # All-inconclusive fusion is defined, not a crash.
    fused_none = fuse({"audio_visual": av})
    assert fused_none["assessment"] == "INSUFFICIENT_EVIDENCE"
    assert fused_none["score"] is None
    # Text reporting renders score=None (dashboard uses the same
    # f-string interpolation over module dicts).
    report = {"analysis_id": "a1", "file_name": "x.mp4",
              "media_type": "video", "file_size": 1, "file_hash": "h",
              "overall_assessment": fused["assessment"],
              "fusion": fused, "modules": modules, "provenance": {},
              "limitations": [], "disclaimer": "evidence only"}
    assert any("score=None" in line for line in report_lines(report))


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


import unittest


class TestAvSyncChannel(unittest.TestCase):
    pass


for _name, _fn in sorted(dict(globals()).items()):
    if _name.startswith("test_") and callable(_fn):
        setattr(TestAvSyncChannel, _name,
                (lambda fn: lambda self: fn())(_fn))
