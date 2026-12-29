import io, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
from PIL import Image
import benchmark_image as bi


def make_jpeg(seed=0, size=32):
    rng = np.random.default_rng(seed)
    a = np.clip(120 + rng.normal(0, 30, (size, size, 3)), 0, 255).astype("uint8")
    buf = io.BytesIO(); Image.fromarray(a).save(buf, "JPEG", quality=90)
    return buf.getvalue()


class TestImageBenchmark(unittest.TestCase):
    def test_split_disjoint_stratified(self):
        names = ([f"fake/{i}.jpg" for i in range(100)] +
                 [f"real/{i}.jpg" for i in range(100)] + ["README.txt"])
        splits = bi.split_names(names, sizes={"train": 10, "dev": 5, "test": 5})
        seen = set()
        for rows in splits.values():
            self.assertEqual(sum(r["label"] for r in rows), len(rows) // 2)
            for r in rows:
                self.assertNotIn(r["name"], seen); seen.add(r["name"])
        # deterministic
        again = bi.split_names(names, sizes={"train": 10, "dev": 5, "test": 5})
        self.assertEqual([r["name"] for r in splits["test"]],
                         [r["name"] for r in again["test"]])

    def test_feature_vector_shape_and_finite(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            heur, x = bi.featurize_bytes(make_jpeg(), os.path.join(d, "a.jpg"))
        self.assertEqual(len(x), len(bi.FEATURE_NAMES))
        self.assertTrue(all(np.isfinite(x)))
        self.assertGreaterEqual(heur, 0.0); self.assertLessEqual(heur, 1.0)

    def test_transforms_decode(self):
        data = make_jpeg()
        for kind in bi.TRANSFORMS:
            out = bi.transform(data, kind, seed=1)
            im = Image.open(io.BytesIO(out)); im.load()
            self.assertEqual(im.size, (32, 32))
        # noise is deterministic for a fixed seed
        self.assertEqual(bi.transform(data, "noise_sigma5", 7),
                         bi.transform(data, "noise_sigma5", 7))

    def test_logreg_separates_toy(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(-2, 0.5, (50, 3)), rng.normal(2, 0.5, (50, 3))])
        y = [0] * 50 + [1] * 50
        model = bi.train_logreg(X.tolist(), y)
        scores = bi.apply_platt(bi.predict_z(model, X.tolist()), 1.0, 0.0)
        self.assertGreater(bi.auc_rank(scores, y), 0.99)

    def test_auc_rank_ties(self):
        self.assertAlmostEqual(bi.auc_rank([0.5, 0.5, 0.9], [0, 1, 1]), 0.75)
        self.assertIsNone(bi.auc_rank([0.1, 0.2], [1, 1]))


if __name__ == "__main__":
    unittest.main()
