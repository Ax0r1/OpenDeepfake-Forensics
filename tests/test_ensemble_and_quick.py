"""Tests for the --quick generalisation probe and ensemble fusion.

No torch/GPU/dataset required: augmentation, sampler weights, probe
subsampling and fusion-weight selection are pure functions.
"""
import importlib.util
import random
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows():
    out = [{"id": f"b{i}", "label": 0, "attack_id": "-"} for i in range(100)]
    for attack, n in (("A01", 300), ("A02", 100), ("A03", 50)):
        out += [{"id": f"{attack}_{i}", "label": 1, "attack_id": attack}
                for i in range(n)]
    return out


def test_sampler_weights_balance_class_and_attack():
    module = load("train_audio_gpu")
    data = rows()
    weights = module.sampler_weights(data)
    bon_mass = sum(w for w, r in zip(weights, data) if r["label"] == 0)
    assert bon_mass == pytest.approx(0.5)
    for attack in ("A01", "A02", "A03"):
        mass = sum(w for w, r in zip(weights, data)
                   if r["attack_id"] == attack)
        assert mass == pytest.approx(0.5 / 3)


def test_probe_subset_balanced_across_attacks():
    module = load("train_audio_gpu")
    data = [{"id": f"b{i}", "label": 0, "attack_id": "-"} for i in range(500)]
    for attack in ("A07", "A17", "A18"):
        data += [{"id": f"{attack}_{i}", "label": 1, "attack_id": attack}
                 for i in range(500)]
    probe = module.probe_subset(data, 90, seed=42)
    assert sum(r["label"] for r in probe) == 90
    assert sum(1 - r["label"] for r in probe) == 90
    for attack in ("A07", "A17", "A18"):
        assert sum(1 for r in probe if r["attack_id"] == attack) == 30
    assert [r["id"] for r in probe] == \
        [r["id"] for r in module.probe_subset(data, 90, seed=42)]


def test_augment_preserves_shape_and_bounds():
    module = load("train_audio_gpu")
    wave = np.sin(np.linspace(0, 40, 64600)).astype(np.float32) * 0.5
    for seed in range(20):
        out = module.augment(wave, random.Random(seed))
        assert out.shape == wave.shape
        assert out.dtype == np.float32
        assert np.abs(out).max() <= 1.0


def test_ensemble_weight_selected_on_given_scores_only():
    module = load("ensemble_audio")
    labels = [0, 0, 1, 1]
    perfect = [0.1, 0.2, 0.8, 0.9]
    reversed_scores = [0.9, 0.8, 0.2, 0.1]
    weight, auc = module.select_weight(perfect, reversed_scores, labels)
    assert weight > 0.5  # LFCC side wins, tie-broken toward equal
    assert auc == pytest.approx(1.0)
    weight, _ = module.select_weight(reversed_scores, perfect, labels)
    assert weight < 0.5


def test_ensemble_fuse_and_per_attack():
    module = load("ensemble_audio")
    fused = module.fuse([0.9], [0.9], 0.5)
    assert fused[0] == pytest.approx(0.9)
    data = [{"label": 0, "attack_id": "-"}, {"label": 0, "attack_id": "-"},
            {"label": 1, "attack_id": "A17"}, {"label": 1, "attack_id": "A18"}]
    result = module.per_attack([0.1, 0.2, 0.9, 0.3], data)
    assert result["A17"]["roc_auc"] == pytest.approx(1.0)
    assert result["A18"]["roc_auc"] == pytest.approx(1.0)
    assert result["A17"]["spoof_samples"] == 1
