import csv, json, os, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opendeepfake.adapters import (ArchitectureAdapter, SPECS, interpret_logits,
                                   preprocess_image, preprocess_waveform)
from opendeepfake.competition import (export_predictions, load_manifest,
                                      reproducibility_manifest)
from opendeepfake.evaluation import (balanced_accuracy, eer_with_threshold,
                                    group_bootstrap_ci, mcc, min_dcf,
                                    reliability_diagram, risk_coverage,
                                    tpr_at_fpr)
from opendeepfake.fusion import (fuse, isotonic_fit, learned_model,
                                 temperature_scale)
from opendeepfake.jobs import JobStore, owner_id
from opendeepfake.registry import get_model, list_models


class TestAdapters(unittest.TestCase):
    def test_specs_all_architectures(self):
        for name in ("xception", "efficientnet-b4", "vit-base", "cnn-gru-temporal",
                     "aasist", "rawnet2", "wav2vec2", "syncnet"):
            self.assertIn(name, SPECS)
            self.assertIn("preprocessing", SPECS[name])
            self.assertIn("score_direction", SPECS[name])

    def test_interpret_logits_contract(self):
        self.assertGreater(interpret_logits([0.0, 2.0]), 0.8)
        self.assertLess(interpret_logits([2.0, 0.0]), 0.2)
        self.assertAlmostEqual(interpret_logits([0.0]), 0.5)
        with self.assertRaises(ValueError):
            interpret_logits([1, 2, 3])

    def test_preprocessing_shapes(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.png"
            Image.new("RGB", (64, 64), (120, 120, 120)).save(p)
            self.assertEqual(preprocess_image(p, SPECS["xception"]).shape, (1, 3, 299, 299))
            self.assertEqual(preprocess_image(p, SPECS["vit-base"]).shape, (1, 3, 224, 224))
        self.assertEqual(preprocess_waveform([0.1] * 8000, SPECS["aasist"], 8000).shape,
                         (1, 64600))

    def test_adapter_no_weights_no_fabrication(self):
        a = ArchitectureAdapter("aasist")
        self.assertEqual(a.status, "CHECKPOINT_MISSING")
        with self.assertRaises(RuntimeError):
            a.predict_waveform([0.0] * 16000)
        b = ArchitectureAdapter("xception", checkpoint="/nonexistent.pt")
        self.assertEqual(b.status, "CHECKPOINT_MISSING")


class TestDiagnosticHonesty(unittest.TestCase):
    def test_no_operational_classifier_claimed(self):
        # Only the bundled trained LFCC-MLP audio and face models may
        # claim this; every diagnostic/adapter entry must stay
        # non-operational.
        for m in list_models():
            if m["name"] in ("lfcc-mlp-ensemble", "face-open-ensemble"):
                self.assertTrue(m.get("operational_classifier"))
                self.assertEqual(m["evidence_kind"], "trained_model")
            else:
                self.assertFalse(m.get("operational_classifier"), m["name"])
        self.assertEqual(get_model("signal-image-forensics")["evidence_kind"],
                         "diagnostic_signal")

    def test_fusion_trained_synthetic_calibrated(self):
        model = learned_model()
        self.assertIn("synthetic", model["trained_on"])
        self.assertIsNotNone(model["weights"])
        f = fuse({"image": {"available": True, "score": 0.9, "confidence": 0.9}})
        self.assertIsNotNone(f["learned_score"])
        self.assertIsNotNone(f["calibrated_score"])
        self.assertIn("not proof", f["note"])

    def test_calibration_methods(self):
        scores, labels = [0.1, 0.2, 0.8, 0.9] * 10, [0, 0, 1, 1] * 10
        self.assertIn("temperature", temperature_scale(scores, labels))
        iso = isotonic_fit(scores, labels)
        pts = [y for _, y in iso["points"]]
        self.assertEqual(pts, sorted(pts))


class TestJobs(unittest.TestCase):
    def test_persistent_bounded_ownership(self):
        with tempfile.TemporaryDirectory() as td:
            db = str(Path(td) / "jobs.db")
            s = JobStore(db, max_pending=2)
            s.create("job-1", owner_id("k1"))
            s.update("job-1", "completed", analysis_id="a1", report={"x": 1})
            # survives reopen (persistent)
            s2 = JobStore(db, max_pending=2)
            self.assertEqual(s2.get("job-1", owner=owner_id("k1"))["status"], "completed")
            self.assertIsNone(s2.get("job-1", owner=owner_id("other")))
            self.assertEqual(s2.get_report("a1", owner=owner_id("k1")), {"x": 1})
            self.assertIsNone(s2.get_report("a1", owner=owner_id("other")))
            s2.create("job-2", owner_id("k1")); s2.create("job-3", owner_id("k1"))
            with self.assertRaises(RuntimeError):
                s2.create("job-4", owner_id("k1"))


class TestCompetition(unittest.TestCase):
    def test_manifest_and_export(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            man = td / "m.csv"
            with open(man, "w", newline="") as f:
                w = csv.writer(f); w.writerow(["id", "path", "label"])
                w.writerow(["s1", "a.jpg", 1])
            rows = load_manifest(man)
            self.assertEqual(rows[0]["id"], "s1")
            preds = [{"id": "s1", "path": "a.jpg", "score": 0.7,
                      "assessment": "POTENTIALLY_MANIPULATED", "error": None}]
            export_predictions(preds, td / "out.csv")
            self.assertIn("s1,0.7", (td / "out.csv").read_text())
            export_predictions(preds, td / "out.json", columns=("id", "score"))
            self.assertEqual(json.loads((td / "out.json").read_text())[0]["score"], 0.7)
            repro = reproducibility_manifest(preds, man)
            self.assertEqual(repro["samples"], 1)
            self.assertTrue(repro["manifest_sha256"])


class TestMetricsCorrectness(unittest.TestCase):
    def test_new_metrics(self):
        s, y = [0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]
        self.assertEqual(balanced_accuracy(s, y), 1.0)
        self.assertEqual(mcc(s, y), 1.0)
        self.assertEqual(tpr_at_fpr(s, y, 0.0), 1.0)
        self.assertEqual(eer_with_threshold(s, y)["eer"], 0.0)
        self.assertEqual(min_dcf(s, y)["min_dcf"], 0.0)
        self.assertEqual(len(reliability_diagram(s, y)), 10)
        self.assertEqual(risk_coverage(s, y)[-1]["coverage"], 1.0)
        ci = group_bootstrap_ci(s * 10, y * 10, ["a", "a", "b", "b"] * 10)
        self.assertEqual(ci["groups"], 2)


class TestApiAuth(unittest.TestCase):
    def test_auth_consistent_all_endpoints(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("fastapi not installed")
        os.environ["ODF_API_KEY"] = "testkey"
        with tempfile.TemporaryDirectory() as td:
            os.environ["ODF_DB_PATH"] = str(Path(td) / "api.db")
            import opendeepfake.api as api
            api._store = None; api._sem = None
            c = TestClient(api.app)
            self.assertEqual(c.get("/api/v1/health").status_code, 200)
            for method, url in [("get", "/api/v1/models"), ("get", "/api/v1/models/xception"),
                                ("get", "/api/v1/jobs"), ("get", "/api/v1/jobs/x"),
                                ("delete", "/api/v1/jobs/x"),
                                ("get", "/api/v1/reports/x"),
                                ("get", "/api/v1/reports/x/download"),
                                ("get", "/api/v1/system/status"),
                                ("get", "/api/v1/benchmarks")]:
                self.assertEqual(getattr(c, method)(url).status_code, 401, url)
            h = {"x-api-key": "testkey"}
            self.assertEqual(c.get("/api/v1/models", headers=h).status_code, 200)
            self.assertEqual(c.delete("/api/v1/jobs/x", headers=h).status_code, 404)


if __name__ == "__main__":
    unittest.main()
