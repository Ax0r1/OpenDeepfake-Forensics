import base64, csv, hashlib, json, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
ROOT = Path(__file__).resolve().parents[1]

import numpy as np
from opendeepfake.face_forensics import (
    BLOCK_LAYOUT, FACE_DIM, analyze_face_rgb, block_slices,
    face_features, load_checkpoint, localise_face, predict, skin_mask)
from opendeepfake.detectors.image import analyze_image
from opendeepfake.detectors.video import pool_face_scores
from opendeepfake.registry import list_models

SAMPLE = ROOT / "samples" / "face_sample"


def sample_rows():
    return list(csv.DictReader((SAMPLE / "manifest.csv").open()))


_sample_paths = {}
_sample_tmp = None


def sample_image(row):
    """Path to a sample image, decoding the base64 bundle when the
    JPEG files are absent (text-only repository pushes)."""
    global _sample_tmp
    rel = row["path"]
    if rel in _sample_paths:
        return _sample_paths[rel]
    path = SAMPLE / rel
    if not path.is_file():
        bundle = json.loads(
            (SAMPLE / "sample_images.json").read_text(encoding="utf-8"))["images"]
        entry = bundle[rel]
        data = base64.b64decode(entry["base64"])
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
        if _sample_tmp is None:
            _sample_tmp = tempfile.TemporaryDirectory(prefix="odf-test-sample-")
        path = Path(_sample_tmp.name) / Path(rel).name
        path.write_bytes(data)
    _sample_paths[rel] = path
    return path


class TestFaceFrontEnd(unittest.TestCase):
    def test_feature_dim_and_layout(self):
        self.assertEqual(FACE_DIM, 316)
        self.assertEqual(sum(d for _, d in BLOCK_LAYOUT), 316)
        slices = block_slices()
        self.assertEqual(slices["localisation"].stop, 316)
        rgb = np.full((256, 256, 3), 128.0, dtype=np.float32)
        vec, layout, loc = face_features(rgb)
        self.assertEqual(vec.shape, (316,))
        self.assertEqual(layout, BLOCK_LAYOUT)
        self.assertTrue(np.all(np.isfinite(vec)))
        self.assertTrue(loc["fallback"])

    def test_no_face_no_score(self):
        for rgb in (np.full((256, 256, 3), 128.0),
                    np.tile([210.0, 170, 140], (256, 256, 1)),
                    np.tile(np.linspace(0, 255, 256)[None, :, None], (256, 1, 3))):
            out = analyze_face_rgb(rgb.astype(np.float32))
            self.assertFalse(out["face_found"], out)
            self.assertIsNone(out["score"])

    def test_yunet_fallback_blank_and_env_off(self):
        # Optional YuNet fallback must never invent a face on a blank
        # image, and ODF_YUNET=off disables it entirely (core stays
        # dependency-free without OpenCV).
        import os
        from opendeepfake.face_forensics import yunet_localise
        rgb = np.full((256, 256, 3), 128.0, dtype=np.float32)
        self.assertIsNone(yunet_localise(rgb, max_width_frac=1.0))
        old = os.environ.get("ODF_YUNET")
        os.environ["ODF_YUNET"] = "off"
        try:
            self.assertIsNone(yunet_localise(rgb, max_width_frac=1.0))
        finally:
            if old is None:
                del os.environ["ODF_YUNET"]
            else:
                os.environ["ODF_YUNET"] = old

    def test_skin_mask_shape(self):
        rgb = np.tile([210.0, 170, 140], (64, 64, 1)).astype(np.float32)
        self.assertEqual(skin_mask(rgb).shape, (64, 64))
        self.assertGreater(skin_mask(rgb).mean(), 0.9)

    def test_localise_sample_face(self):
        rows = sample_rows()
        real = [r for r in rows if r["label"] == "0"][0]
        from opendeepfake.face_forensics import load_rgb
        rgb = load_rgb(sample_image(real))
        loc = localise_face(rgb)
        self.assertIsNotNone(loc)
        x0, y0, x1, y1 = loc["box"]
        self.assertTrue(0 <= x0 < x1 <= rgb.shape[1])
        self.assertTrue(0 <= y0 < y1 <= rgb.shape[0])


class TestFaceCheckpoint(unittest.TestCase):
    def test_checkpoint_loads_and_predicts(self):
        ck = load_checkpoint()
        self.assertIsNotNone(ck, "bundled face checkpoint missing")
        self.assertEqual(ck["feature_dim"], 316)
        self.assertIn("dev_threshold", ck)
        # Dev-selected recalibration (2026-12-30): MLP-heavy fusion
        # plus small-face offset; see scripts/recalibrate_face.py.
        self.assertEqual(ck["fusion"]["weights"],
                         {"face_mlp": 0.8, "face_logreg": 0.2})
        cal = ck["small_face_calibration"]
        self.assertEqual(cal["max_image_side"], 320)
        self.assertEqual(cal["max_box_width"], 120)
        self.assertEqual(cal["logit_offset"], -1.0)
        self.assertIn("eval_metrics", ck)
        self.assertIn("limitations", ck)
        out = predict(ck, np.zeros(316))
        self.assertTrue(0.0 <= out["score"] <= 1.0)
        with self.assertRaises(ValueError):
            predict(ck, np.zeros(10))

    def test_missing_checkpoint_returns_none(self):
        self.assertIsNone(load_checkpoint(ROOT / "checkpoints" / "does_not_exist.json"))

    def test_registry_face_model(self):
        models = {m["name"]: m for m in list_models()}
        self.assertIn("face-open-ensemble", models)
        face = models["face-open-ensemble"]
        self.assertEqual(face["status"], "trained_operational")
        self.assertTrue(face["operational_classifier"])
        self.assertIn("FaceForensics", face["limitations"])

    def test_sample_images_scored_through_image_detector(self):
        rows = sample_rows()
        self.assertLessEqual(len(rows), 60)
        scored = 0
        for r in rows:
            res = analyze_image(sample_image(r))
            face = res.evidence.get("face_model") or {}
            if face.get("score") is not None:
                scored += 1
                self.assertTrue(res.operational_classifier)
                self.assertEqual(res.evidence_kind, "trained_model")
                self.assertIn("dsp_heuristic_score", res.evidence)
        # Most held-out sample faces must pass the localisation gate.
        self.assertGreaterEqual(scored, int(0.7 * len(rows)))

    def test_no_face_image_is_inconclusive_leaning(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "blank.jpg"
            from PIL import Image
            Image.fromarray(np.full((256, 256, 3), 128, np.uint8)).save(p)
            res = analyze_image(p)
            self.assertFalse(res.operational_classifier)
            self.assertFalse(res.evidence.get("face_scored"))
            self.assertTrue(0.35 < res.score < 0.65)
            self.assertLess(res.confidence, 0.4)


class TestVideoPooling(unittest.TestCase):
    def test_pool_face_scores(self):
        self.assertIsNone(pool_face_scores([]))
        self.assertAlmostEqual(pool_face_scores([0.5]), 0.5, places=6)
        self.assertGreater(pool_face_scores([0.9] * 10), 0.85)
        self.assertLess(pool_face_scores([0.1] * 10), 0.15)
        # One outlier frame is trimmed away with >=10 frames.
        pooled = pool_face_scores([0.1] * 19 + [0.99])
        self.assertLess(pooled, 0.2)


class TestFaceQuick(unittest.TestCase):
    def run_quick(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "face_quick.py"), *args],
            capture_output=True, text=True, timeout=600, cwd=ROOT)

    def test_sample_mode(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "results.json"
            r = self.run_quick("--sample", "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("AUC=", r.stdout)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["mode"], "bundled_sample")
            self.assertGreater(payload["coverage"], 0.7)
            # Existing results are never overwritten.
            r2 = self.run_quick("--sample", "--out", str(out))
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertEqual(json.loads(out.read_text())["mode"], "bundled_sample")
            self.assertTrue(list(Path(td).glob("results_*.json")))

    def test_missing_data_path_fails_without_results(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "results.json"
            r = self.run_quick("--data", str(Path(td) / "nope"), "--out", str(out))
            self.assertEqual(r.returncode, 2)
            self.assertFalse(out.exists())

    def test_generic_real_fake_layout(self):
        rows = sample_rows()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "data"
            for label, name in ((0, "real"), (1, "fake")):
                (root / name).mkdir(parents=True)
                sel = [r for r in rows if int(r["label"]) == label][:6]
                for i, r in enumerate(sel):
                    shutil.copy(sample_image(r), root / name / f"{name}_{i}.jpg")
            out = Path(td) / "results.json"
            r = self.run_quick("--data", str(root), "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["layout"], "generic")


if __name__ == "__main__":
    unittest.main()
