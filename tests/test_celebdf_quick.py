import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "celebdf_quick", ROOT / "scripts" / "celebdf_quick.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_find_and_collect_balanced(tmp_path):
    (tmp_path / "Celeb-real").mkdir()
    (tmp_path / "YouTube-real").mkdir()
    (tmp_path / "Celeb-synthesis").mkdir()
    for i in range(5):
        (tmp_path / "Celeb-real" / f"r{i}.mp4").touch()
        (tmp_path / "Celeb-synthesis" / f"f{i}.mp4").touch()
    base, real_dirs, fake_dir = mod.find_root(str(tmp_path))
    assert base == tmp_path and len(real_dirs) == 2
    items, n_real, n_fake = mod.collect(real_dirs, fake_dir, 6)
    assert (n_real, n_fake) == (5, 5)
    assert len(items) == 6
    assert sum(label for _, label in items) == 3


def test_member_status_names_absent():
    status = mod.member_status()
    assert set(status) >= {"onnxruntime", "clip_vit_l14", "dinov2_large",
                           "communityforensics", "univfd_head",
                           "video_head_core"}
    assert all(v in ("present", "ABSENT", "present (ships in repo)")
               for v in status.values())
