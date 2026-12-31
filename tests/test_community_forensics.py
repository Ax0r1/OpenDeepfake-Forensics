import os, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from opendeepfake.community_forensics import cf_max_logit, find_model, fuse_cf


class TestCommunityForensicsOptional(unittest.TestCase):
    def test_absent_model_no_score(self):
        old = os.environ.get("ODF_CF_MODEL")
        os.environ["ODF_CF_MODEL"] = "off"
        try:
            self.assertIsNone(find_model())
            self.assertIsNone(cf_max_logit([np.zeros((256, 256, 3), np.uint8)]))
        finally:
            if old is None:
                del os.environ["ODF_CF_MODEL"]
            else:
                os.environ["ODF_CF_MODEL"] = old

    def test_empty_crops_no_score(self):
        self.assertIsNone(cf_max_logit([]))
        self.assertIsNone(cf_max_logit(None))

    def test_fusion_math_and_missing_config(self):
        cfg = {"w_cf": 0.5, "head_mu": 0.0, "head_sd": 1.0,
               "cf_mu": 0.0, "cf_sd": 1.0, "platt_a": 1.0, "platt_b": 0.0}
        self.assertAlmostEqual(fuse_cf(0.5, 0.0, cfg), 0.5)
        self.assertGreater(fuse_cf(0.5, 2.0, cfg), 0.5)
        self.assertLess(fuse_cf(0.5, -2.0, cfg), 0.5)
        self.assertIsNone(fuse_cf(0.5, None, cfg))

    def test_notice_present(self):
        p = ROOT / "docs" / "competition" / "COMMUNITYFORENSICS_NOTICE.md"
        self.assertTrue(p.exists())
        text = p.read_text()
        self.assertIn("MIT", text)
        self.assertIn("Jeongsoo Park", text)


if __name__ == "__main__":
    unittest.main()
