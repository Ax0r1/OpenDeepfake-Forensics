import subprocess, sys, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

class IncompleteFixes(unittest.TestCase):
    def test_checkpoint_download_requires_license_ack(self):
        r = subprocess.run([sys.executable, str(ROOT/"scripts/download_checkpoints.py"),
                            "download", "xception"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("REFUSED", r.stdout)
    def test_checkpoint_list(self):
        r = subprocess.run([sys.executable, str(ROOT/"scripts/download_checkpoints.py"),
                            "list"], capture_output=True, text=True)
        self.assertIn("CC BY-NC", r.stdout)
    def test_gpu_test_honest(self):
        r = subprocess.run([sys.executable, str(ROOT/"scripts/gpu_test.py")],
                           capture_output=True, text=True)
        self.assertTrue("NOT_RUN" in r.stdout or "PASS" in r.stdout)
    def test_syncnet_status_honest(self):
        from opendeepfake.syncnet_training import syncnet_status
        s = syncnet_status()
        self.assertIn(s["status"], ("NOT_RUN", "READY_TO_TRAIN"))
    def test_c2pa_level_explicit(self):
        from opendeepfake.provenance import analyze_provenance
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(b"hello"); path = f.name
        try:
            r = analyze_provenance(path)
            self.assertIn("validation_level", r["c2pa"])
            self.assertIn("cryptographic_validation", r["c2pa"])
        finally:
            os.unlink(path)
    def test_dataset_requests_exist(self):
        t = (ROOT/"docs/competition/DATASET_REQUESTS.md").read_text()
        for name in ("FaceForensics++", "Celeb-DF", "FakeAVCeleb", "DFDC"):
            self.assertIn(name, t)
    def test_version_kept(self):
        self.assertIn('version = "1.1.0"', (ROOT/"pyproject.toml").read_text())

if __name__ == "__main__":
    unittest.main()
