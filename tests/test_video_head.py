import json, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from opendeepfake.video_head import (BOUNDARY_DIM, CLIP_DIM, boundary_features,
                                     clip_feature_vector, load_head_checkpoint,
                                     predict_head)


class TestVideoHead(unittest.TestCase):
    def test_checkpoint_loads_and_predicts(self):
        ck = load_head_checkpoint()
        self.assertIsNotNone(ck)
        self.assertEqual(ck["clip_dim"], CLIP_DIM)
        score, z = predict_head(ck, np.zeros(CLIP_DIM))
        self.assertTrue(0.0 <= score <= 1.0)

    def test_boundary_dim(self):
        rgb = np.full((256, 256, 3), 150.0)
        rgb[60:200, 70:190] = 190.0
        loc = {"box": (70, 50, 190, 210)}
        feats = boundary_features(rgb, loc)
        self.assertEqual(len(feats), BOUNDARY_DIM)
        self.assertTrue(np.all(np.isfinite(feats)))

    def test_clip_vector_layout(self):
        frame = {"vector310": np.zeros(310), "boundary": np.zeros(BOUNDARY_DIM),
                 "face_score": 0.8, "member_std": 0.01}
        vec = clip_feature_vector([frame] * 4, 1.0, 0.5)
        self.assertEqual(len(vec), CLIP_DIM)
        self.assertIsNone(clip_feature_vector([], 0.0, 0.0))

    def test_results_report_honest(self):
        p = ROOT / "benchmarks" / "video_head_results.json"
        if not p.exists():
            self.skipTest("video head not trained")
        d = json.loads(p.read_text())
        self.assertIn("Not Celeb-DF", d["is_not"])
        self.assertIn("acceptance_rule_preset", d)
        if d["accepted"]:
            self.assertGreaterEqual(
                d["head"]["dev_auc"],
                d["baseline_current"]["dev_auc"]
                + d["acceptance_rule_preset"]["min_dev_auc_gain"])


    def test_ffpp_report_honest(self):
        p = ROOT / "benchmarks" / "ffpp_video_head_results.json"
        if not p.exists():
            self.skipTest("ffpp head not trained")
        d = json.loads(p.read_text())
        self.assertIn("Not Celeb-DF", d["is_not"])
        self.assertEqual(d["protocol"]["identity_overlap_with_benchmark"], 0)
        self.assertGreater(d["benchmark_untouched"]["auc"],
                           d["before_shipped_head_benchmark"]["auc"])
        ck = load_head_checkpoint()
        self.assertTrue(ck.get("ensemble"))


if __name__ == "__main__":
    unittest.main()
