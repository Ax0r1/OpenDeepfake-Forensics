"""Strengthening 2027-01-01: audio extra-OC, AV v2, face threshold.

Evidence and selection protocols:
benchmarks/strengthening_2027_01_01.json. These tests check wiring
and contracts only; they do not claim benchmark accuracy.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opendeepfake.audio_extra_oc import (extra_oc_score, fit_extra_oc,  # noqa: E402
                                        valid_extra_oc)
from opendeepfake.audio_lfcc import load_checkpoint, predict  # noqa: E402
from opendeepfake.av_sync_channel import shift_audio  # noqa: E402
from opendeepfake.av_sync_v2 import (METHOD_DSP_V2, analyze_series_v2,  # noqa: E402
                                    load_av_calibration_v2)

SR, FPS, DUR = 16000, 25, 5.0


def _clip(seed):
    """Syllable-burst audio + frame-difference motion (product semantics)."""
    rng = np.random.default_rng(seed)
    n = int(DUR * FPS)
    env = np.zeros(n)
    t = 0
    while t < n - 10:
        burst = rng.integers(4, 10)
        gap = rng.integers(2, 8)
        env[t:t + burst] = rng.uniform(0.5, 1.0) * np.hanning(burst + 2)[1:-1]
        t += burst + gap
    tt = np.arange(int(DUR * SR)) / SR
    carrier = 0.6 * np.sin(2 * np.pi * 140 * tt) + 0.3 * rng.standard_normal(tt.size)
    audio = (carrier * np.repeat(env, SR // FPS)[:tt.size]).astype(float)
    motion = np.abs(np.diff(env, prepend=env[0])) * 3
    motion = np.maximum(motion + rng.normal(0, 0.02, n), 0)
    return audio, motion


def test_extra_oc_fit_score_contract():
    rng = np.random.default_rng(0)
    bona = rng.normal(0, 1, (300, 439))
    oc = fit_extra_oc(bona)
    assert valid_extra_oc(oc)
    near = extra_oc_score(oc, bona[0])
    far = extra_oc_score(oc, bona[0] + 3.0)
    assert np.isfinite(near) and far > near


def test_audio_checkpoint_has_extra_oc_and_predicts():
    ck = load_checkpoint(str(ROOT / "checkpoints"
                             / "audio_lfcc_mlp_asvspoof2019.json"))
    assert ck is not None and valid_extra_oc(ck["extra_oc"])
    assert ck["fusion"]["weights"]["extra_oc_gmm"] == 0.10
    rng = np.random.default_rng(1)
    r = predict(ck, rng.normal(0, 1, 224), extra=rng.normal(0, 1, 439),
                phys=rng.normal(0, 1, 204))
    assert 0.0 <= r["score"] <= 1.0
    assert r["extra_oc_score"] is not None
    assert "extra_oc_gmm" in r["component_logits"]


def test_audio_legacy_checkpoint_without_extra_oc_still_predicts():
    ck = json.loads((ROOT / "checkpoints"
                     / "audio_lfcc_mlp_asvspoof2019.json").read_text())
    del ck["extra_oc"]
    del ck["fusion"]["weights"]["extra_oc_gmm"]
    rng = np.random.default_rng(2)
    r = predict(ck, rng.normal(0, 1, 224), extra=rng.normal(0, 1, 439),
                phys=rng.normal(0, 1, 204))
    assert 0.0 <= r["score"] <= 1.0 and r["extra_oc_score"] is None


def test_av_v2_offset_recovery_and_aligned():
    cal = load_av_calibration_v2()
    assert cal is not None and cal["status"] == "FITTED"
    audio, motion = _clip(3)
    r = analyze_series_v2(audio, SR, motion, FPS, calibration=cal)
    assert r["method"] == METHOD_DSP_V2
    assert r["evidence"]["verdict"] == "IN_SYNC" and r["score"] < 0.35
    r = analyze_series_v2(shift_audio(audio, SR, 0.24), SR, motion, FPS,
                          calibration=cal)
    assert r["evidence"]["verdict"] == "OUT_OF_SYNC"
    assert abs(r["evidence"]["offset_s"] - 0.24) < 0.10
    r = analyze_series_v2(shift_audio(audio, SR, -0.24), SR, motion, FPS,
                          calibration=cal)
    assert r["evidence"]["offset_s"] < -0.14


def test_av_v2_silence_padding_stays_in_sync():
    cal = load_av_calibration_v2()
    audio, motion = _clip(4)
    padded = np.concatenate([np.zeros(int(0.8 * SR)), audio])
    motion_pad = np.concatenate([np.zeros(int(0.8 * FPS)), motion])
    r = analyze_series_v2(padded, SR, motion_pad, FPS, calibration=cal)
    assert r["evidence"]["verdict"] == "IN_SYNC"


def test_face_threshold_strengthened_version_unchanged():
    ck = json.loads((ROOT / "checkpoints"
                     / "face_open_ensemble.json").read_text())
    assert ck["version"] == "1.1.0"
    assert ck["dev_threshold"] == 0.39
    assert ck["threshold_selection"]["previous_threshold"] == 0.4811
