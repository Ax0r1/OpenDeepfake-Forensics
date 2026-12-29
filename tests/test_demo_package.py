"""Regression tests for the competition demo package (v1.1.0).

Covers scripts/demo.sh end to end, CLI/API media-kind enforcement,
upload validation, the ASGI entry point, the dashboard upload flow and
the bilingual demo document. Optional stacks (FastAPI / Streamlit) are
skipped with an explicit reason when not installed.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def make_png(path):
    from PIL import Image
    import numpy as np
    rng = np.random.default_rng(7)
    a = np.clip(120 + rng.normal(0, 6, (128, 128, 3)), 0, 255)
    Image.fromarray(a.astype("uint8")).save(path)


def make_wav(path, sr=16000, seconds=1):
    import numpy as np
    t = np.arange(sr * seconds) / sr
    x = 0.4 * np.sin(2 * np.pi * 220 * t)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())


class TestDemoScript(unittest.TestCase):
    def test_demo_script_end_to_end(self):
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            self.skipTest("ffmpeg/ffprobe not installed")
        script = ROOT / "scripts" / "demo.sh"
        self.assertTrue(script.is_file())
        with tempfile.TemporaryDirectory() as td:
            env = {**os.environ, "PYTHON": sys.executable}
            # Invoke via sh: snapshot uploads do not preserve file modes.
            r = subprocess.run(["sh", str(script), td], capture_output=True, text=True,
                               env=env, timeout=300)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("demo-ok", r.stdout)
            for name in ("sample_image.jpg", "sample_audio.wav", "sample_video.mp4"):
                self.assertTrue((Path(td) / "samples" / name).is_file(), name)
            for kind in ("image", "audio", "video"):
                report = json.loads(
                    (Path(td) / "reports" / f"{kind}_report.json").read_text())
                self.assertEqual(report["media_type"], kind)
                self.assertIn(kind, report["modules"])
            self.assertTrue((Path(td) / "reports" / "heatmap.png").is_file())
            self.assertTrue(
                (Path(td) / "reports" / "video_report.pdf")
                .read_bytes().startswith(b"%PDF"))


class TestKindEnforcement(unittest.TestCase):
    def test_cli_kind_mismatch_rejected(self):
        from opendeepfake.cli import main
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "a.wav"; make_wav(wav)
            self.assertEqual(main(["analyze", "image", str(wav)]), 2)
            self.assertEqual(main(["analyze", "audio", str(wav)]), 0)

    def test_media_type_for(self):
        from opendeepfake.security import media_type_for
        with tempfile.TemporaryDirectory() as td:
            png = Path(td) / "a.png"; make_png(png)
            wav = Path(td) / "a.wav"; make_wav(wav)
            self.assertEqual(media_type_for("a.png", png.read_bytes()), "image")
            self.assertEqual(media_type_for("a.wav", wav.read_bytes()), "audio")
            # Reliable-magic formats without the magic, unsupported
            # extensions and empty uploads are all rejected.
            self.assertIsNone(media_type_for("fake.jpg", b"not an image........"))
            self.assertIsNone(media_type_for("x.exe", b"MZ123456"))
            self.assertIsNone(media_type_for("a.png", b""))
            # Extension/magic disagreement is rejected.
            self.assertIsNone(media_type_for("a.png", wav.read_bytes()))


class TestApiDemoFlow(unittest.TestCase):
    def setUp(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("fastapi not installed (pip install -e .[api])")
        self.td = tempfile.TemporaryDirectory()
        self._env = {k: os.environ.get(k) for k in ("ODF_DB_PATH", "ODF_API_KEY")}
        os.environ["ODF_DB_PATH"] = str(Path(self.td.name) / "api.db")
        os.environ.pop("ODF_API_KEY", None)
        import opendeepfake.api as api
        api._store = None; api._sem = None
        self.api = api
        self.client = TestClient(api.app)

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.api._store = None; self.api._sem = None
        self.td.cleanup()

    def test_upload_validation_and_full_flow(self):
        c = self.client
        self.assertEqual(c.get("/api/v1/health").json()["version"], "1.1.0")
        png = Path(self.td.name) / "a.png"; make_png(png)
        wav = Path(self.td.name) / "a.wav"; make_wav(wav)
        # Kind-specific endpoint rejects other kinds and invalid files
        # up front (400), instead of queueing a job that fails later.
        r = c.post("/api/v1/analyze/image",
                   files={"file": ("a.wav", wav.read_bytes(), "audio/wav")})
        self.assertEqual(r.status_code, 400, r.text)
        r = c.post("/api/v1/analyze/image",
                   files={"file": ("fake.jpg", b"not an image........", "image/jpeg")})
        self.assertEqual(r.status_code, 400, r.text)
        r = c.post("/api/v1/analyze",
                   files={"file": ("x.exe", b"MZ123456", "application/octet-stream")})
        self.assertEqual(r.status_code, 400, r.text)
        r = c.post("/api/v1/analyze/image",
                   files={"file": ("a.png", b"", "image/png")})
        self.assertEqual(r.status_code, 400, r.text)
        # Full flow: submit -> poll -> report -> PDF -> delete, and the
        # per-job temp directory is cleaned up afterwards.
        before = set(glob.glob(os.path.join(tempfile.gettempdir(), "odf-api-*")))
        r = c.post("/api/v1/analyze/image",
                   files={"file": ("a.png", png.read_bytes(), "image/png")})
        self.assertEqual(r.status_code, 202, r.text)
        job_id = r.json()["job_id"]
        job = {}
        for _ in range(100):
            job = c.get(f"/api/v1/jobs/{job_id}").json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.2)
        self.assertEqual(job["status"], "completed", job)
        report = c.get(f"/api/v1/reports/{job['analysis_id']}")
        self.assertEqual(report.status_code, 200)
        self.assertEqual(report.json()["media_type"], "image")
        pdf = c.get(f"/api/v1/reports/{job['analysis_id']}/download",
                    params={"format": "pdf"})
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        self.assertEqual(c.delete(f"/api/v1/jobs/{job_id}").status_code, 200)
        after = set(glob.glob(os.path.join(tempfile.gettempdir(), "odf-api-*")))
        self.assertEqual(after - before, set(), "job temp dir leaked")

    def test_asgi_entry_point_reexports_app(self):
        sys.path.insert(0, str(ROOT))
        try:
            import app.api.main as entry
        finally:
            sys.path.remove(str(ROOT))
        self.assertIs(entry.app, self.api.app)


class TestDashboardDemoFlow(unittest.TestCase):
    def test_dashboard_pages_and_image_upload(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:
            self.skipTest("streamlit not installed (pip install -e .[dashboard])")
        with tempfile.TemporaryDirectory() as td:
            os.environ["ODF_DB_PATH"] = str(Path(td) / "dash.db")
            png = Path(td) / "a.png"; make_png(png)
            at = AppTest.from_file(str(ROOT / "app" / "dashboard" / "app.py"),
                                   default_timeout=60).run()
            self.assertEqual([str(e.value) for e in at.exception], [])
            self.assertEqual(len(at.selectbox[0].options), 16)
            at.selectbox[0].set_value("Image Analysis").run()
            at.file_uploader[0].set_value(
                ("a.png", png.read_bytes(), "image/png")).run()
            at.button[0].click().run()
            self.assertEqual([str(e.value) for e in at.exception], [])
            self.assertTrue(at.subheader, "assessment subheader missing")
            # Malformed benchmark JSON shows an error, not a crash.
            at.selectbox[0].set_value("Benchmark Results").run()
            at.file_uploader[0].set_value(
                ("bad.json", b"{not json", "application/json")).run()
            self.assertEqual([str(e.value) for e in at.exception], [])
            self.assertTrue(at.error, "expected a handled error message")

    def test_dashboard_source_hardening(self):
        src = (ROOT / "src" / "opendeepfake" / "dashboard.py").read_text()
        self.assertIn("sanitize_filename(up.name)", src)
        self.assertNotIn('page=="Reports"', src)  # unreachable page branch


class TestDemoDocument(unittest.TestCase):
    def test_demo_doc_bilingual_and_linked(self):
        doc = (ROOT / "docs" / "competition" / "DEMO.md").read_text()
        self.assertIn("scripts/demo.sh", doc)
        self.assertTrue(any("\u0600" <= ch <= "\u06ff" for ch in doc),
                        "Arabic section missing")
        self.assertNotIn("Per" + "sian", doc)
        readme = (ROOT / "README.md").read_text()
        self.assertIn("docs/competition/DEMO.md", readme)
        self.assertIn("scripts/demo.sh", readme)


if __name__ == "__main__":
    unittest.main()
