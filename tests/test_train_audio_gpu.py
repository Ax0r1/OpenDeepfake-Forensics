"""Unit tests for scripts/train_audio_gpu.py protocol parsing/manifests.

Uses a tiny synthetic ASVspoof-2019-LA-shaped tree (empty .flac files);
no torch, GPU or real dataset is required.
"""
import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "train_audio_gpu.py"


def load_module():
    spec = importlib.util.spec_from_file_location("train_audio_gpu", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_fake_la(root):
    """Create LA/ with official protocol names and empty flac files."""
    la = root / "LA"
    protocols = la / "ASVspoof2019_LA_cm_protocols"
    protocols.mkdir(parents=True)
    data = {
        "train": ("ASVspoof2019.LA.cm.train.trn.txt",
                  "ASVspoof2019_LA_train",
                  [("LA_0079", "LA_T_1000001", "-", "bonafide"),
                   ("LA_0079", "LA_T_1000002", "A01", "spoof"),
                   ("LA_0080", "LA_T_1000003", "A06", "spoof")]),
        "dev": ("ASVspoof2019.LA.cm.dev.trl.txt",
                "ASVspoof2019_LA_dev",
                [("LA_0001", "LA_D_1000001", "-", "bonafide"),
                 ("LA_0001", "LA_D_1000002", "A03", "spoof")]),
        "eval": ("ASVspoof2019.LA.cm.eval.trl.txt",
                 "ASVspoof2019_LA_eval",
                 [("LA_1001", "LA_E_1000001", "-", "bonafide"),
                  ("LA_1001", "LA_E_1000002", "A07", "spoof"),
                  ("LA_1002", "LA_E_1000003", "A19", "spoof")]),
    }
    for protocol_name, folder, rows in data.values():
        lines = [f"{spk} {fid} - {attack} {key}"
                 for spk, fid, attack, key in rows]
        (protocols / protocol_name).write_text("\n".join(lines) + "\n")
        flac = la / folder / "flac"
        flac.mkdir(parents=True)
        for _, fid, _, _ in rows:
            (flac / f"{fid}.flac").write_bytes(b"")
    return la


def test_parse_protocol_labels_and_attacks(tmp_path):
    module = load_module()
    la = make_fake_la(tmp_path)
    rows = module.parse_protocol(
        la / "ASVspoof2019_LA_cm_protocols"
        / "ASVspoof2019.LA.cm.eval.trl.txt")
    assert [(r["id"], r["label"], r["attack_id"]) for r in rows] == [
        ("LA_E_1000001", 0, "-"),
        ("LA_E_1000002", 1, "A07"),
        ("LA_E_1000003", 1, "A19"),
    ]
    assert rows[0]["speaker_id"] == "LA_1001"


def test_parse_protocol_rejects_bad_lines(tmp_path):
    module = load_module()
    bad = tmp_path / "bad.txt"
    bad.write_text("LA_1 LA_T_1 - A01 unknown_key\n")
    with pytest.raises(ValueError):
        module.parse_protocol(bad)
    bad.write_text("LA_1 LA_T_1 - - bonafide\nLA_1 LA_T_1 - A01 spoof\n")
    with pytest.raises(ValueError):
        module.parse_protocol(bad)


def test_build_manifests_writes_csvs(tmp_path):
    module = load_module()
    la = make_fake_la(tmp_path)
    manifest_dir = tmp_path / "manifests"
    manifests = module.build_manifests(la, manifest_dir)
    assert {split: len(rows) for split, rows in manifests.items()} == {
        "train": 3, "dev": 2, "eval": 3}
    for split, rows in manifests.items():
        csv_path = manifest_dir / f"asvspoof2019_la_{split}.csv"
        with open(csv_path, newline="") as fh:
            written = list(csv.DictReader(fh))
        assert len(written) == len(rows)
        assert written[0]["split"] == split
        assert Path(written[0]["path"]).name.endswith(".flac")
        assert {int(r["label"]) for r in written} == {0, 1}


def test_build_manifests_accepts_parent_folder(tmp_path):
    module = load_module()
    make_fake_la(tmp_path)
    manifests = module.build_manifests(tmp_path, tmp_path / "m")
    assert len(manifests["train"]) == 3


def test_build_manifests_missing_audio_raises(tmp_path):
    module = load_module()
    la = make_fake_la(tmp_path)
    (la / "ASVspoof2019_LA_eval" / "flac" / "LA_E_1000002.flac").unlink()
    with pytest.raises(FileNotFoundError, match="missing"):
        module.build_manifests(la, tmp_path / "m")


def test_build_manifests_missing_dataset_raises(tmp_path):
    module = load_module()
    with pytest.raises(FileNotFoundError, match="LA.zip"):
        module.build_manifests(tmp_path / "nope", tmp_path / "m")


def test_fast_metrics_known_values():
    module = load_module()
    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [1, 0, 1, 0]
    assert module.roc_auc(scores, labels) == pytest.approx(0.75)
    perfect = module.eer_with_threshold([0.9, 0.8, 0.2, 0.1],
                                        [1, 1, 0, 0])
    assert perfect["eer"] == 0.0
    assert perfect["threshold"] == pytest.approx(0.8)
    summary = module.summarise(scores, labels, threshold=0.5)
    assert summary["samples"] == 4
    assert summary["tp"] == 1 and summary["fp"] == 1
    assert summary["balanced_accuracy"] == pytest.approx(0.5)


def test_limit_per_class_is_balanced_and_deterministic():
    module = load_module()
    rows = [{"id": str(i), "label": i % 2} for i in range(20)]
    limited = module.limit_per_class(rows, 3, seed=42)
    assert len(limited) == 6
    assert sum(r["label"] for r in limited) == 3
    again = module.limit_per_class(rows, 3, seed=42)
    assert [r["id"] for r in limited] == [r["id"] for r in again]


def test_missing_torch_or_gpu_is_a_clear_error(tmp_path):
    """Without torch/CUDA the script must refuse, not fake a run."""
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch installed here; GPU path is exercised manually")
    la = make_fake_la(tmp_path)
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--data", str(la),
         "--manifest-dir", str(tmp_path / "m"),
         "--checkpoint", str(tmp_path / "audio_gpu.pt"),
         "--results", str(tmp_path / "results.json")],
        capture_output=True, text=True)
    assert out.returncode != 0
    assert "PyTorch is not installed" in (out.stdout + out.stderr)
    assert not (tmp_path / "audio_gpu.pt").exists()
    assert not (tmp_path / "results.json").exists()
    # Manifests are still built before the refusal.
    assert (tmp_path / "m" / "asvspoof2019_la_train.csv").exists()
