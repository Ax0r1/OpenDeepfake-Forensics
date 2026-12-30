import json, math, subprocess, sys, tempfile, unittest, wave
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opendeepfake.security import validate_file, sanitize_filename, safe_join, ValidationError
from opendeepfake.service import analyze
from opendeepfake.fusion import fuse, calibrate
from opendeepfake.evaluation import metrics, bootstrap_ci
from opendeepfake.datasets import DatasetAdapter
from opendeepfake.training import train_logistic, predict, train_fusion
from opendeepfake.reporting import write_pdf
from opendeepfake.provenance import analyze_provenance
from opendeepfake.registry import list_models, PretrainedAdapter
from opendeepfake.explainability import waveform_points

def make_image(path, spliced=False):
    from PIL import Image
    import numpy as np
    rng = np.random.default_rng(7)
    a = np.clip(120 + rng.normal(0, 6, (256, 256, 3)) +
                np.linspace(0, 40, 256)[None, :, None], 0, 255)
    if spliced:
        a[60:150, 60:150] = np.clip(200 + rng.normal(0, 45, (90, 90, 3)), 0, 255)
    Image.fromarray(a.astype("uint8")).save(path, quality=92)

def make_wav(path, synthetic=False, sr=16000, seconds=3):
    import numpy as np
    t = np.arange(sr * seconds) / sr
    if synthetic:
        x = 0.5 * np.sin(2 * math.pi * 140 * t)
    else:
        rng = np.random.default_rng(3)
        f0 = 140 + 25 * np.sin(2 * math.pi * 0.7 * t) + rng.normal(0, 4, len(t))
        phase = np.cumsum(2 * math.pi * f0 / sr)
        x = 0.4 * np.sin(phase) + 0.15 * np.sin(2 * phase) + rng.normal(0, 0.02, len(t))
    x = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())

class Tmp(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.dir = Path(self.td.name)
    def tearDown(self):
        self.td.cleanup()

class TestSecurity(Tmp):
    def test_sanitize_traversal(self):
        self.assertEqual(sanitize_filename("../../etc/passwd.jpg"), "passwd.jpg")
        with self.assertRaises(ValidationError):
            safe_join(self.dir, "../evil.jpg") if False else sanitize_filename("..")
    def test_validate_image(self):
        p = self.dir / "a.jpg"; make_image(p)
        info = validate_file(p); self.assertEqual(info["media_type"], "image")
    def test_magic_mismatch_rejected(self):
        p = self.dir / "fake.jpg"; p.write_bytes(b"not an image at all........")
        with self.assertRaises(ValidationError):
            validate_file(p)
    def test_oversize_rejected(self):
        p = self.dir / "a.jpg"; make_image(p)
        with self.assertRaises(ValidationError):
            validate_file(p, max_bytes=10)
    def test_unsupported_extension(self):
        p = self.dir / "x.exe"; p.write_bytes(b"MZ123456")
        with self.assertRaises(ValidationError):
            validate_file(p)

class TestImage(Tmp):
    def test_clean_vs_spliced(self):
        clean, spliced = self.dir / "c.jpg", self.dir / "s.jpg"
        make_image(clean); make_image(spliced, spliced=True)
        rc, rs = analyze(clean), analyze(spliced)
        self.assertTrue(rc.modules["image"]["available"])
        self.assertGreater(rs.modules["image"]["score"], rc.modules["image"]["score"])
        self.assertIn(rc.overall_assessment,
                      ("LIKELY_AUTHENTIC","INCONCLUSIVE","POTENTIALLY_MANIPULATED"))
    def test_heatmap_written(self):
        p = self.dir / "a.jpg"; make_image(p)
        r = analyze(p, heatmap_dir=self.dir)
        self.assertTrue(Path(r.modules["image"]["evidence"]["heatmap"]).is_file())

class TestAudio(Tmp):
    def test_natural_vs_synthetic(self):
        nat, syn = self.dir / "n.wav", self.dir / "s.wav"
        make_wav(nat); make_wav(syn, synthetic=True)
        rn, rs = analyze(nat), analyze(syn)
        self.assertTrue(rn.modules["audio"]["available"])
        self.assertGreater(rs.modules["audio"]["score"], rn.modules["audio"]["score"])
    def test_waveform_points(self):
        p = self.dir / "n.wav"; make_wav(p)
        self.assertGreater(len(waveform_points(p)), 10)

class TestVideoAV(Tmp):
    def test_video_pipeline(self):
        vid = self.dir / "v.mp4"
        r = subprocess.run(["ffmpeg","-v","error","-y","-f","lavfi",
            "-i","testsrc=duration=3:size=320x240:rate=10","-f","lavfi",
            "-i","sine=frequency=220:duration=3","-shortest",
            "-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac",str(vid)],
            capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        rep = analyze(vid, fps=2.0)
        self.assertTrue(rep.modules["video"]["available"], rep.modules["video"])
        self.assertGreaterEqual(rep.modules["video"]["evidence"]["frames_analyzed"], 4)
        self.assertIn("audio_visual", rep.modules)

class TestFusionEval(unittest.TestCase):
    def test_missing_modality_not_negative(self):
        f = fuse({"image": {"available": True, "score": 0.9, "confidence": 0.9},
                  "audio": {"available": False, "score": None, "confidence": 0}})
        self.assertEqual(f["assessment"], "POTENTIALLY_MANIPULATED")
        self.assertIn("audio", f["unavailable_modules"])
    def test_contradiction_inconclusive(self):
        f = fuse({"image": {"available": True, "score": 0.95, "confidence": 0.9},
                  "audio": {"available": True, "score": 0.05, "confidence": 0.9}})
        self.assertTrue(f["contradiction"]); self.assertEqual(f["assessment"], "INCONCLUSIVE")
    def test_no_evidence(self):
        self.assertEqual(fuse({})["assessment"], "INSUFFICIENT_EVIDENCE")
    def test_metrics_perfect(self):
        m = metrics([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
        self.assertEqual(m["accuracy"], 1.0); self.assertEqual(m["roc_auc"], 1.0)
        self.assertIsNotNone(bootstrap_ci([0.1,0.2,0.8,0.9]*5, [0,0,1,1]*5))
    def test_calibrate(self):
        c = calibrate([0.1, 0.9] * 10, [0, 1] * 10)
        self.assertIn("a", c)

class TestDatasetsTraining(Tmp):
    def test_adapter_group_split_no_leakage(self):
        man = self.dir / "m.csv"
        rows = ["path,label,group"] + [f"/x/{i}.mp4,{i%2},g{i//2}" for i in range(20)]
        man.write_text("\n".join(rows))
        ad = DatasetAdapter("celeb-df", man); ad.load()
        self.assertEqual(ad.summary()["samples"], 20)
        tr, va, te = ad.split()
        groups = [{r["group"] for r in part} for part in (tr, va, te)]
        self.assertFalse(groups[0] & groups[1]); self.assertFalse(groups[0] & groups[2])
    def test_train_logistic_learns(self):
        X = [[0.1],[0.2],[0.8],[0.9]] * 10; y = [0,0,1,1] * 10
        model = train_logistic(X, y)
        self.assertGreater(predict(model, [[0.95]])[0], predict(model, [[0.05]])[0])
    def test_train_fusion_checkpoint(self):
        rows = [{"image": 0.1, "audio": 0.2}, {"image": 0.9}, {"image": 0.85, "audio": 0.8},
                {"audio": 0.1}, {"image": 0.2, "audio": 0.1}, {"image": 0.95, "audio": 0.9}]
        train_fusion(rows, [0,1,1,0,0,1], self.dir / "ckpt")
        self.assertTrue((self.dir / "ckpt" / "fusion_checkpoint.json").is_file())
        self.assertTrue((self.dir / "ckpt" / "MODEL_CARD.md").is_file())

class TestReportsRegistry(Tmp):
    def test_pdf_and_provenance(self):
        p = self.dir / "a.jpg"; make_image(p)
        rep = analyze(p)
        pdf = write_pdf(rep.to_dict(), self.dir / "r.pdf")
        self.assertTrue(Path(pdf).read_bytes().startswith(b"%PDF"))
        prov = analyze_provenance(p)
        self.assertEqual(prov["c2pa"]["status"], "credential_unavailable")
        json.loads(rep.to_json())
    def test_registry_honest_status(self):
        models = list_models()
        self.assertTrue(any(m["status"] == "diagnostic_operational" for m in models))
        self.assertEqual(sorted(m["name"] for m in models
                                if m.get("operational_classifier")),
                         ["face-open-ensemble", "lfcc-mlp-ensemble"])
        self.assertTrue(any(m["status"] == "CHECKPOINT_MISSING" for m in models))
        adapter = PretrainedAdapter("xception")
        with self.assertRaises(RuntimeError):
            adapter.predict_tensor(None)

if __name__ == "__main__":
    unittest.main()
