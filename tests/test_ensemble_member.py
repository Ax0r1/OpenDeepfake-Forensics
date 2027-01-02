import os, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from opendeepfake.ensemble_member import (ensemble_score, find_clip_model,
                                          load_ensemble_config)


class TestEnsembleOptional(unittest.TestCase):
    def test_absent_clip_no_score(self):
        old = os.environ.get("ODF_CLIP_MODEL")
        os.environ["ODF_CLIP_MODEL"] = "off"
        try:
            self.assertIsNone(find_clip_model())
            self.assertIsNone(ensemble_score(
                [np.zeros((256, 256, 3), np.uint8)], 0.0,
                np.zeros(1035), 0.0))
        finally:
            if old is None:
                del os.environ["ODF_CLIP_MODEL"]
            else:
                os.environ["ODF_CLIP_MODEL"] = old

    def test_missing_inputs_no_score(self):
        self.assertIsNone(ensemble_score([], 0.0, np.zeros(1035), 0.0))
        self.assertIsNone(ensemble_score(
            [np.zeros((256, 256, 3), np.uint8)], None,
            np.zeros(1035), 0.0))
        self.assertIsNone(ensemble_score(
            [np.zeros((256, 256, 3), np.uint8)], 0.0, None, 0.0))

    def test_shipped_config_loads(self):
        cfg = load_ensemble_config()
        self.assertIsNotNone(cfg)
        self.assertAlmostEqual(sum(cfg["weights"].values()), 1.95)
        # UnivFD is a standardised z-space member, not a blend.
        self.assertAlmostEqual(cfg["weights"]["univfd"], 0.3)
        self.assertIn("univfd", cfg["member_dev_stats"])
        self.assertEqual(len(cfg["heads"]["clipdinoT3000"]["coef"]), 1792)
        self.assertEqual(len(cfg["heads"]["joint"]["coef"]), 2059)
        self.assertAlmostEqual(cfg["benchmark"]["auc"], 0.907)
        self.assertEqual(len(cfg["univfd"]["coef"]), 768)
        self.assertAlmostEqual(
            cfg["univfd"]["alpha_dev_selected"], 0.15)
        self.assertAlmostEqual(
            cfg["univfd"]["ensemble_benchmark_auc"], 0.9159)
        # Diverse-signal pass 2027-01-01 members.
        self.assertAlmostEqual(cfg["weights"]["sbiSyn100"], 0.2)
        self.assertAlmostEqual(cfg["weights"]["ocFeatResid"], 0.15)
        self.assertAlmostEqual(cfg["weights"]["augClip100"], 0.15)
        self.assertAlmostEqual(cfg["weights"]["patternClip1000"], 0.1)
        self.assertEqual(len(cfg["heads"]["sbiSyn100"]["coef"]), 768)
        self.assertEqual(cfg["heads"]["sbiSyn100"]["input"], "clip")
        self.assertEqual(len(cfg["heads"]["augClip100"]["coef"]), 768)
        self.assertEqual(
            len(cfg["heads"]["patternClip1000"]["coef"]), 1803)
        self.assertEqual(cfg["heads"]["patternClip1000"]["input"],
                         "featclip")
        self.assertEqual(len(cfg["oc_feat"]["basis"]), 64)
        self.assertEqual(len(cfg["oc_feat"]["basis"][0]), 1035)
        for name in ("sbiSyn100", "ocFeatResid", "augClip100",
                     "patternClip1000"):
            self.assertIn(name, cfg["member_dev_stats"])
        after = cfg["diverse_pass_2027_01_01"]["after"]
        self.assertAlmostEqual(after["bench_auc"], 0.9, places=3)
        # NeuralTextures reweight 2027-01-01 (dev+LOFO selection).
        self.assertAlmostEqual(cfg["weights"]["cf"], 0.2)
        self.assertAlmostEqual(cfg["weights"]["clipT100"], 0.0)
        self.assertAlmostEqual(cfg["weights"]["clipdinoT100"], 0.05)
        self.assertAlmostEqual(cfg["weights"]["dinoT3000"], 0.15)
        nt = cfg["nt_reweight_2027_01_01"]
        self.assertGreater(
            nt["after"]["dev_family_auc"]["NeuralTextures"],
            nt["before"]["dev_family_auc"]["NeuralTextures"])
        self.assertGreater(
            nt["after"]["bench_family_auc"]["NeuralTextures"],
            nt["before"]["bench_family_auc"]["NeuralTextures"])


if __name__ == "__main__":
    unittest.main()
