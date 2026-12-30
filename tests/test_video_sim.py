import json, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from opendeepfake.detectors.video import pool_face_scores, load_video_calibration
from opendeepfake.av_sync_channel import load_av_calibration


class TestVideoSim(unittest.TestCase):
    def test_pool_methods(self):
        self.assertIsNone(pool_face_scores([]))
        self.assertAlmostEqual(pool_face_scores([0.2, 0.8], "mean_prob"), 0.5)
        self.assertAlmostEqual(pool_face_scores([0.1, 0.5, 0.9], "median"), 0.5)
        self.assertGreater(pool_face_scores([0.9] * 6, "q75"), 0.8)

    def test_calibrations_load(self):
        cal = load_video_calibration()
        self.assertIsNotNone(cal)
        self.assertIn(cal["pooling"], ("shipped_trimmed_logit", "mean_prob",
                                       "median", "q75", "trimmed_mean_prob"))
        av = load_av_calibration()
        self.assertIsNotNone(av)
        self.assertEqual(av["status"], "FITTED")

    def test_benchmark_report_honest(self):
        p = ROOT / "benchmarks" / "video_sim_results.json"
        if not p.exists():
            self.skipTest("benchmark not run")
        d = json.loads(p.read_text())
        self.assertIn("Not Celeb-DF", d["is_not"])
        self.assertEqual(set(d["families"]),
                         {"morph_anim", "synthetic_anim", "blend_video", "splice_video"})
        self.assertIn("inconclusive_band", d)
        self.assertEqual(d["av_calibration"]["calibration"]["status"], "FITTED")

    def test_generation_helpers(self):
        from video_quick import animate, blend_frame, auc, eer
        rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
        self.assertEqual(animate(rgb, 0.5).shape, (64, 64, 3))
        donor = np.full((64, 64, 3), 200, dtype=np.uint8)
        out = blend_frame(rgb, donor, 0.75, 4)
        self.assertGreater(out[32, 32, 0], 120)
        self.assertAlmostEqual(auc([0.9, 0.1], [1, 0]), 1.0)
        self.assertAlmostEqual(eer([0.9, 0.1], [1, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
