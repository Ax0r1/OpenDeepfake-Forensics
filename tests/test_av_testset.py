"""Own AV test-set generator tests (synthetic; not external accuracy)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import av_testset as A  # noqa: E402


def test_identities_disjoint_split():
    ids = A.load_identities()
    assert len(ids) == 12
    assert len({i for i, _ in ids}) == 12


def test_speech_and_vc_shapes():
    rng = np.random.default_rng(7)
    audio, openness = A.synth_utterance(rng, 140.0)
    assert len(audio) == int(A.DUR_S * A.SR)
    assert len(openness) == int(A.DUR_S * A.FPS)
    assert np.abs(audio).max() > 0.05
    vc = A.voice_convert(audio, rng)
    assert len(vc) == len(audio)
    warped = A.warp_audio(audio, rng)
    assert len(warped) == len(audio)


def test_first_identity_families_and_labels():
    clips = []
    for c in A.build_clips():
        clips.append(c)
        if len(clips) == 7:
            break
    fams = {c["family"]: c["label"] for c in clips}
    assert fams == {
        "real": 0, "fake_audio_real_video": 1,
        "real_audio_fake_mouth": 1, "both_fake": 1,
        "lip_sync_shift": 1, "voice_conversion_like": 1,
        "cross_identity_dub": 1}
    assert all(c["split"] == "dev" for c in clips)
    r = A.evaluate_clip(clips[0])
    assert r["v2"]["verdict"] in ("IN_SYNC", "OUT_OF_SYNC", "INCONCLUSIVE")


def test_auc_eer_helpers():
    assert A.auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert A.eer([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 0.0
