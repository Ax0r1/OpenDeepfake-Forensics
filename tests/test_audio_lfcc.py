import copy, json, math, sys, tempfile, unittest, wave
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from opendeepfake.audio_lfcc import (EXTRA_DIM, FEATURE_DIM, PHYS_DIM,
                                     extra_pooled, lfcc_pooled,
                                     load_checkpoint, phys_pooled, predict)
from opendeepfake.detectors.audio import analyze_audio


def make_wav(path, sr=16000, seconds=2):
    t = np.arange(sr * seconds) / sr
    x = 0.4 * np.sin(2 * math.pi * 140 * t) + 0.1 * np.sin(2 * math.pi * 280 * t)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


class TestLfcc(unittest.TestCase):
    def test_pooled_shape_and_finite(self):
        rng = np.random.default_rng(0)
        v = lfcc_pooled(rng.normal(0, 0.1, 16000 * 2), 16000)
        self.assertEqual(v.shape, (FEATURE_DIM,))
        self.assertTrue(np.all(np.isfinite(v)))

    def test_phys_pooled_shape_and_finite(self):
        rng = np.random.default_rng(1)
        v = phys_pooled(rng.normal(0, 0.1, 16000 * 2), 16000)
        self.assertEqual(v.shape, (PHYS_DIM,))
        self.assertTrue(np.all(np.isfinite(v)))
        v = phys_pooled(np.zeros(8000), 8000)
        self.assertEqual(v.shape, (PHYS_DIM,))

    def test_resample_and_short_audio(self):
        v = lfcc_pooled(np.zeros(8000), 8000)
        self.assertEqual(v.shape, (FEATURE_DIM,))

    def test_bundled_checkpoint_predicts(self):
        ck = load_checkpoint()
        self.assertIsNotNone(ck, "trained LFCC checkpoint must be bundled")
        self.assertEqual(ck["feature_dim"], FEATURE_DIM)
        dsp = {k: 0.1 for k in ck["dsp"]["features"]}
        dsp["centroid_mean_hz"] = 1000.0
        dsp["duration_s"] = 3.0
        out = predict(ck, np.zeros(FEATURE_DIM), dsp)
        self.assertGreaterEqual(out["score"], 0.0)
        self.assertLessEqual(out["score"], 1.0)
        self.assertIsNotNone(out["dsp_logreg_score"])

    def test_extra_pooled_shape_and_finite(self):
        rng = np.random.default_rng(1)
        # speech-like: harmonic stack with amplitude modulation + noise
        t = np.arange(16000 * 3) / 16000
        x = (0.3 * np.sin(2 * math.pi * 120 * t)
             + 0.15 * np.sin(2 * math.pi * 360 * t)) * (0.5 + 0.5 * np.sin(2 * math.pi * 3 * t))
        x = x + rng.normal(0, 0.01, len(t))
        v = extra_pooled(x, 16000)
        self.assertEqual(v.shape, (EXTRA_DIM,))
        self.assertTrue(np.all(np.isfinite(v)))

    def test_extra_resample_and_short_audio(self):
        for x, sr in [(np.zeros(8000), 8000), (np.zeros(1600), 16000),
                      (np.random.default_rng(2).normal(0, 0.1, 44100), 44100)]:
            v = extra_pooled(x, sr)
            self.assertEqual(v.shape, (EXTRA_DIM,))
            self.assertTrue(np.all(np.isfinite(v)))

    def test_checkpoint_has_extra_stacking_components(self):
        ck = load_checkpoint()
        self.assertIsNotNone(ck)
        self.assertEqual(ck.get("extra_dim"), EXTRA_DIM)
        self.assertIn("extra", ck)
        self.assertTrue(ck["extra"]["members"])
        self.assertEqual(len(ck["extra"]["logreg"]["w"]), EXTRA_DIM)
        weights = ck["fusion"]["weights"]
        for name in ("lfcc_mlp", "extra_mlp", "extra_logreg", "dsp_logreg"):
            self.assertIn(name, weights)
            self.assertIn(name, ck["fusion"]["logit_mu"])
            self.assertGreater(ck["fusion"]["logit_sd"][name], 0)
        # measured eval metrics are recorded, not fabricated placeholders
        self.assertGreater(ck["eval_metrics"]["roc_auc"], 0.9)
        self.assertLess(ck["eval_metrics"]["eer"], 0.15)

    def test_predict_with_extra_components(self):
        ck = load_checkpoint()
        dsp = {k: 0.1 for k in ck["dsp"]["features"]}
        dsp["centroid_mean_hz"] = 1000.0
        dsp["duration_s"] = 3.0
        rng = np.random.default_rng(3)
        out = predict(ck, rng.normal(0, 1, FEATURE_DIM), dsp,
                      extra=rng.normal(0, 1, EXTRA_DIM))
        self.assertGreaterEqual(out["score"], 0.0)
        self.assertLessEqual(out["score"], 1.0)
        self.assertIsNotNone(out["extra_mlp_score"])
        self.assertIsNotNone(out["extra_logreg_score"])
        self.assertEqual(set(out["component_logits"]),
                         {"lfcc_mlp", "extra_mlp", "extra_logreg", "dsp_logreg",
                          "extra_oc_gmm"})
        # legacy call without extra still returns a defined score
        legacy = predict(ck, np.zeros(FEATURE_DIM), dsp)
        self.assertGreaterEqual(legacy["score"], 0.0)
        self.assertLessEqual(legacy["score"], 1.0)
        self.assertIsNone(legacy["extra_mlp_score"])

    def test_phys_oc_component_and_legacy_checkpoint(self):
        ck = load_checkpoint()
        self.assertIn("phys_oc", ck)
        self.assertEqual(ck["phys_oc"]["pca_dim"], 64)
        self.assertEqual(ck["phys_oc"]["phys_dim"], PHYS_DIM)
        weights = ck["fusion"]["weights"]
        for name in ("lfcc_mlp", "extra_mlp", "phys_mlp", "phys_oc_gmm"):
            # 0.225 each since the 2027-01-01 extra_oc member (0.10)
            self.assertEqual(weights[name], 0.225)
            self.assertIn(name, ck["fusion"]["logit_mu"])
            self.assertGreater(ck["fusion"]["logit_sd"][name], 0)
        rng = np.random.default_rng(4)
        out = predict(ck, rng.normal(0, 1, FEATURE_DIM),
                      extra=rng.normal(0, 1, EXTRA_DIM),
                      phys=rng.normal(0, 1, PHYS_DIM))
        self.assertIsNotNone(out["phys_oc_score"])
        self.assertTrue(math.isfinite(out["phys_oc_score"]))
        self.assertIn("phys_oc_gmm", out["component_logits"])
        self.assertEqual(out["component_logits"]["phys_oc_gmm"],
                         out["phys_oc_score"])  # raw score, not a logit
        # Legacy checkpoint without phys_oc (old equal-thirds weights)
        # keeps working and simply has no one-class component.
        legacy = copy.deepcopy(ck)
        del legacy["phys_oc"]
        legacy["fusion"]["weights"] = {"lfcc_mlp": 1 / 3, "extra_mlp": 1 / 3,
                                       "phys_mlp": 1 / 3, "extra_logreg": 0.0,
                                       "dsp_logreg": 0.0}
        out = predict(legacy, rng.normal(0, 1, FEATURE_DIM),
                      extra=rng.normal(0, 1, EXTRA_DIM),
                      phys=rng.normal(0, 1, PHYS_DIM))
        self.assertIsNone(out["phys_oc_score"])
        self.assertNotIn("phys_oc_gmm", out["component_logits"])
        self.assertGreaterEqual(out["score"], 0.0)
        self.assertLessEqual(out["score"], 1.0)
        # A malformed phys_oc block is rejected, never silently used.
        bad = copy.deepcopy(ck)
        bad["phys_oc"]["pca_dim"] = 32
        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "bad.json"
            bp.write_text(json.dumps(bad))
            self.assertIsNone(load_checkpoint(bp))

    def test_analyze_audio_uses_trained_model(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.wav"
            make_wav(p)
            r = analyze_audio(p)
            self.assertTrue(r.available)
            self.assertEqual(r.evidence_kind, "trained_model")
            self.assertIn("trained_model", r.evidence)
            self.assertIn("phys_oc_score", r.evidence["trained_model"])
            self.assertGreaterEqual(r.score, 0.0)
            self.assertLessEqual(r.score, 1.0)


if __name__ == "__main__":
    unittest.main()
