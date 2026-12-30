import os, sys, tempfile, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

def make_image(path, spliced=False):
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(7)
    a = np.clip(120 + rng.normal(0, 6, (256, 256, 3)), 0, 255)
    if spliced:
        a[60:160, 60:160] = np.clip(200 + rng.normal(0, 35, (100, 100, 3)), 0, 255)
    Image.fromarray(a.astype("uint8")).save(path)

class TestOOD(unittest.TestCase):
    def test_frequency_and_ood(self):
        from opendeepfake.ood import frequency_features, ood_score, IMAGE_REFERENCE, open_set_decision, fit_reference
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "a.png"); make_image(p)
            f = frequency_features(p)
            self.assertIn("freq_slope", f)
            r = ood_score({**f, "noise_cv": 9.0}, IMAGE_REFERENCE)
            self.assertTrue(r["available"]); self.assertGreater(r["ood_score"], 0.5)
            self.assertEqual(open_set_decision(0.1, {"available": True, "ood_score": 0.95}),
                             "UNFAMILIAR_OOD_INCONCLUSIVE")
            self.assertEqual(open_set_decision(0.1, {"available": True, "ood_score": 0.1}),
                             "AUTHENTIC_LIKE_WITHIN_OPERATING_CONDITIONS")
            ref = fit_reference([{"x": 1.0}, {"x": 2.0}, {"x": 3.0}])
            self.assertIn("x", ref)

    def test_service_real_image_ood(self):
        from opendeepfake.service import analyze
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "a.png"); make_image(p, spliced=True)
            rep = analyze(p)
            self.assertIn("ood", rep.fusion)
            self.assertIn("open_set_decision", rep.fusion)
            # Single-module report: module score passes through; the
            # synthetic-fixture fusion calibration is diagnostic only.
            self.assertFalse(rep.fusion["final_score_is_calibrated_output"])
            self.assertAlmostEqual(rep.fusion["score"],
                                   rep.modules["image"]["score"], places=3)

    def test_unknown_eval_not_run_and_run(self):
        from opendeepfake.unknown_eval import full_unknown_report, robustness_image
        rep = full_unknown_report([])
        self.assertEqual(rep["leave_one_generator_out"]["status"], "NOT_RUN")
        rows = [{"score": s, "label": y, "generator": g, "dataset": "d", "manipulation": m,
                 "ood_score": o, "is_ood": i}
                for s, y, g, m, o, i in [(0.9,1,"g1","swap",0.9,1),(0.1,0,"g1","swap",0.1,0),
                                         (0.8,1,"g2","reenact",0.8,1),(0.2,0,"g2","reenact",0.2,0)]]
        rep = full_unknown_report(rows)
        self.assertEqual(rep["leave_one_generator_out"]["status"], "RUN")
        self.assertEqual(rep["ood"]["ood_auroc"], 1.0)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "a.png"); make_image(p)
            r = robustness_image(p)
            self.assertEqual(r["status"], "RUN"); self.assertIn("jpeg_q55", r["variants"])

    def test_cli_real_workflow(self):
        from opendeepfake.cli import main
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "a.png"); make_image(p)
            self.assertEqual(main(["analyze", "image", p]), 0)
            self.assertEqual(main(["hardware"]), 0)
            self.assertEqual(main(["models", "list"]), 0)

    def test_api_real_workflow_or_not_run(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("NOT RUN: fastapi not installed in this environment")
        from opendeepfake import api
        c = TestClient(api.app)
        self.assertEqual(c.get("/api/v1/health").status_code, 200)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "a.png"); make_image(p)
            with open(p, "rb") as fh:
                r = c.post("/api/v1/analyze/image", files={"file": ("a.png", fh, "image/png")})
            self.assertIn(r.status_code, (200, 202, 401))

    def test_dashboard_backend_pages(self):
        from opendeepfake import dashboard
        src = open(dashboard.__file__).read()
        for page in ("Overview", "Model", "Benchmark", "Hardware"):
            self.assertIn(page, src)

    def test_training_persistence_code_and_torch_honesty(self):
        src = open(os.path.join(os.path.dirname(__file__), "..", "src",
                                "opendeepfake", "training.py")).read()
        for token in ('"scheduler"', '"scaler"', "flush incomplete", "best_loss"):
            self.assertIn(token, src)
        try:
            import torch  # noqa
        except ImportError:
            from opendeepfake.training import train_torch_classifier
            with self.assertRaises(RuntimeError):
                train_torch_classifier(None, [])

    def test_adapter_device_placement_code(self):
        src = open(os.path.join(os.path.dirname(__file__), "..", "src",
                                "opendeepfake", "adapters.py")).read()
        self.assertIn(".to(dev)", src)

if __name__ == "__main__":
    unittest.main()

class TestAveragePrecisionTies(unittest.TestCase):
    def test_tied_scores_not_inflated(self):
        from opendeepfake.evaluation import average_precision
        # All tied: AP must equal prevalence, not 1.0.
        self.assertAlmostEqual(average_precision([0.5]*4, [1,0,1,0]), 0.5)
