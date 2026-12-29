import math, sys, tempfile, unittest, wave
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from opendeepfake.audio_lfcc import FEATURE_DIM, lfcc_pooled, load_checkpoint, predict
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

    def test_analyze_audio_uses_trained_model(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "a.wav"
            make_wav(p)
            r = analyze_audio(p)
            self.assertTrue(r.available)
            self.assertEqual(r.evidence_kind, "trained_model")
            self.assertIn("trained_model", r.evidence)
            self.assertGreaterEqual(r.score, 0.0)
            self.assertLessEqual(r.score, 1.0)


if __name__ == "__main__":
    unittest.main()
