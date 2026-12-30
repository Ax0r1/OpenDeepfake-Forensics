"""SBI generator tests: deterministic, bounded, mask-shaped.

Constructed images only; SBI outputs are synthetic training examples,
never a deepfake benchmark. The shipped face checkpoint does not use
SBI augmentation (experiment failed its keep rule; opt-in only).
"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from opendeepfake.sbi import self_blend

BOX = (40, 30, 160, 190)


def make_face(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:220, 0:200]
    img = np.zeros((220, 200, 3))
    img[..., 0] = 180 + 30 * np.sin(xx / 25.0)
    img[..., 1] = 140 + 25 * np.cos(yy / 30.0)
    img[..., 2] = 120 + rng.normal(0, 4, (220, 200))
    face = ((xx - 100) / 60.0) ** 2 + ((yy - 110) / 80.0) ** 2 <= 1
    img[face] += [25, 10, -5]
    return np.clip(img, 0, 255)


class TestSbi(unittest.TestCase):
    def test_shape_range_mask_and_params(self):
        img = make_face()
        out, alpha, params = self_blend(img, BOX, np.random.default_rng(7))
        self.assertEqual(out.shape, img.shape)
        self.assertEqual(alpha.shape, (220, 200, 1))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertGreaterEqual(out.min(), 0.0)
        self.assertLessEqual(out.max(), 255.0)
        self.assertGreaterEqual(alpha.min(), 0.0)
        self.assertLessEqual(alpha.max(), 1.0)
        # Mask is concentrated on the inner face, ~0 at the corners.
        self.assertGreater(alpha[110, 100, 0], 0.5)
        self.assertLess(alpha[0, 0, 0], 0.05)
        self.assertLess(alpha[-1, -1, 0], 0.05)
        for key in ("source_scale", "source_angle_deg", "source_freq",
                    "target_freq", "post", "mask_cx", "mask_cy"):
            self.assertIn(key, params)

    def test_deterministic_per_seed_and_seed_sensitive(self):
        img = make_face()
        a, alpha_a, _ = self_blend(img, BOX, np.random.default_rng(11))
        b, alpha_b, _ = self_blend(img, BOX, np.random.default_rng(11))
        c, _, _ = self_blend(img, BOX, np.random.default_rng(12))
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(alpha_a, alpha_b))
        self.assertFalse(np.array_equal(a, c))

    def test_input_not_mutated(self):
        img = make_face()
        before = img.copy()
        self_blend(img, BOX, np.random.default_rng(3))
        self.assertTrue(np.array_equal(img, before))


if __name__ == "__main__":
    unittest.main()
