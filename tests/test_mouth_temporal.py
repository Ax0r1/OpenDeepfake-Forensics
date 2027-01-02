import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np

from opendeepfake.mouth_temporal import (
    CAP, MIN_FRAMES, STEP, extract_mouth_crops, load_mouth_config,
    mouth_contribution, mouth_features, mouth_scores)


class TestMouthTemporal(unittest.TestCase):
    def test_bounded_extraction_constants(self):
        # At most 64 sampled frames from the first 128 decoded frames.
        self.assertEqual((STEP, CAP), (2, 64))
        self.assertGreaterEqual(MIN_FRAMES, 16)

    def test_absent_when_disabled(self):
        old = os.environ.get("ODF_MOUTH_TEMPORAL")
        os.environ["ODF_MOUTH_TEMPORAL"] = "off"
        try:
            self.assertIsNone(load_mouth_config())
        finally:
            if old is None:
                del os.environ["ODF_MOUTH_TEMPORAL"]
            else:
                os.environ["ODF_MOUTH_TEMPORAL"] = old

    def test_extract_missing_file_absent(self):
        self.assertIsNone(extract_mouth_crops("/nonexistent/video.mp4"))

    def test_feature_dimension_and_finiteness(self):
        rng = np.random.default_rng(0)
        mouth = rng.integers(0, 255, (64, 96, 96, 3), dtype=np.uint8)
        face = rng.integers(0, 255, (64, 64, 64, 3), dtype=np.uint8)
        geom = rng.random((64, 8)).astype(np.float32)
        vec = mouth_features(mouth, face, geom)
        self.assertIsNotNone(vec)
        self.assertEqual(len(vec), 2148)
        self.assertTrue(np.all(np.isfinite(vec)))
        self.assertIsNone(mouth_features(mouth[:8], face[:8], geom[:8]))

    def test_shipped_checkpoint_scores(self):
        cfg = load_mouth_config()
        self.assertIsNotNone(cfg)
        self.assertAlmostEqual(cfg["gamma"], 1 / 4000.0)
        self.assertEqual(len(cfg["feat_mu"]), 2916)
        self.assertEqual(len(cfg["feat_sd"]), 2916)
        weights = {m["name"]: m["weight"] for m in cfg["members"]}
        self.assertAlmostEqual(weights["mouthHcClip"], 0.30)
        self.assertAlmostEqual(weights["mouthHc"], 0.20)
        rng = np.random.default_rng(1)
        hc = rng.normal(0, 1, 2148)
        emb = rng.normal(0, 1, 768)
        pair = np.stack([emb, emb + 0.01])
        scores = mouth_scores(cfg, hc, emb, pair)
        self.assertEqual(set(scores),
                         {"mouthHcClip", "mouthHc", "mouthClipMeanDiff",
                          "mouthRidgeAll"})
        ridge = cfg["ridge_member"]
        self.assertAlmostEqual(ridge["weight"], 0.20)
        self.assertAlmostEqual(ridge["centre"], 0.749675)
        self.assertAlmostEqual(ridge["score_sd"], 0.257945)
        self.assertEqual(len(ridge["coef"]), 2916)
        tight_scores = mouth_scores(cfg, hc, emb, pair,
                                    tight_feat={"mouthTight75": hc,
                                                "mouthTight55": hc})
        self.assertEqual(set(tight_scores),
                         {"mouthHcClip", "mouthHc", "mouthClipMeanDiff",
                          "mouthRidgeAll", "mouthTight75", "mouthTight55"})
        weights_t = {m["name"]: m["weight"] for m in cfg["tight_members"]}
        self.assertAlmostEqual(weights_t["mouthTight75"], 0.10)
        self.assertAlmostEqual(weights_t["mouthTight55"], 0.05)
        self.assertTrue(all(np.isfinite(v) for v in scores.values()))
        contrib = mouth_contribution(cfg, hc, emb, pair)
        self.assertIsNotNone(contrib)
        self.assertTrue(np.isfinite(contrib))
        # Without the CLIP mouth embedding the pair must not score:
        # the weights were dev-selected for the pair together.
        self.assertIsNone(mouth_contribution(cfg, hc, None))
        self.assertIsNone(mouth_contribution(cfg, hc, emb))
        self.assertEqual(set(mouth_scores(cfg, hc, None)), {"mouthHc"})


    def test_ensemble_mouth_absent_when_disabled(self):
        from opendeepfake.ensemble_member import _mouth_contribution
        old = os.environ.get("ODF_MOUTH_TEMPORAL")
        os.environ["ODF_MOUTH_TEMPORAL"] = "off"
        try:
            self.assertIsNone(_mouth_contribution("video.mp4", None))
        finally:
            if old is None:
                del os.environ["ODF_MOUTH_TEMPORAL"]
            else:
                os.environ["ODF_MOUTH_TEMPORAL"] = old


if __name__ == "__main__":
    unittest.main()
