import os, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from opendeepfake.dinov2_member import (dinov2_head_score, find_model,
                                        fuse_dinov2, load_config)


class TestDinov2Optional(unittest.TestCase):
    def test_absent_model_no_score(self):
        old = os.environ.get("ODF_DINOV2_MODEL")
        os.environ["ODF_DINOV2_MODEL"] = "off"
        try:
            self.assertIsNone(find_model())
            self.assertIsNone(
                dinov2_head_score([np.zeros((256, 256, 3), np.uint8)]))
        finally:
            if old is None:
                del os.environ["ODF_DINOV2_MODEL"]
            else:
                os.environ["ODF_DINOV2_MODEL"] = old

    def test_empty_crops_no_score(self):
        self.assertIsNone(dinov2_head_score([]))
        self.assertIsNone(dinov2_head_score(None))

    def test_shipped_config_loads(self):
        cfg = load_config()
        self.assertIsNotNone(cfg)
        self.assertEqual(len(cfg["head_w"]), 1024)
        self.assertAlmostEqual(cfg["w_member"], 0.6)

    def test_fusion_math_and_missing_member(self):
        cfg = {"w_member": 0.6, "head_mu": 0.0, "head_sd": 1.0,
               "mem_mu": 0.0, "mem_sd": 1.0, "platt_a": 1.0,
               "platt_b": 0.0}
        self.assertAlmostEqual(fuse_dinov2(0.5, 0.0, cfg), 0.5)
        self.assertGreater(fuse_dinov2(0.5, 2.0, cfg), 0.5)
        self.assertLess(fuse_dinov2(0.5, -2.0, cfg), 0.5)
        self.assertIsNone(fuse_dinov2(0.5, None, cfg))

    def test_notice_present(self):
        p = ROOT / "docs" / "competition" / "DINOV2_NOTICE.md"
        self.assertTrue(p.exists())
        text = p.read_text()
        self.assertIn("Apache", text)
        self.assertIn("facebook/dinov2-large", text)


if __name__ == "__main__":
    unittest.main()
