#!/bin/sh
# OpenDeepfake Forensics - one-command competition demo (v1.1.0).
#
# Generates deterministic synthetic sample media locally (no download, no
# upload, no API key), then runs the real CLI analyser on an image, an
# audio file and a video, and validates the three JSON reports.
#
# Usage:
#   ./scripts/demo.sh [OUTPUT_DIR]
#   PYTHON=/path/to/python ./scripts/demo.sh
#
# OUTPUT_DIR defaults to artifacts/demo (git-ignored). The samples are
# synthetic fixtures for exercising the pipeline; they are not real
# deepfakes and their scores are not an accuracy claim.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

PYTHON=${PYTHON:-python3}
OUT=${1:-artifacts/demo}
case "$OUT" in
  /*) ;;
  *) OUT="$ROOT/$OUT" ;;
esac
SAMPLES="$OUT/samples"
REPORTS="$OUT/reports"
mkdir -p "$SAMPLES" "$REPORTS"

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "error: ffmpeg and ffprobe are required for the video/audio demo" >&2
  exit 1
fi

# Work from a source checkout without requiring `pip install -e .` first;
# an installed package is used as-is when src/ is already importable.
PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH

echo "== 1/3 Generating synthetic sample media locally in $SAMPLES =="
"$PYTHON" - "$SAMPLES" <<'PYEOF'
import math
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image

samples = Path(sys.argv[1])
rng = np.random.default_rng(42)

# Image: smooth gradient + sensor-like noise with one spliced patch whose
# noise level differs sharply from its surroundings.
img = np.clip(
    120 + rng.normal(0, 6, (256, 256, 3)) + np.linspace(0, 40, 256)[None, :, None],
    0, 255,
)
img[60:150, 60:150] = np.clip(200 + rng.normal(0, 45, (90, 90, 3)), 0, 255)
Image.fromarray(img.astype("uint8")).save(samples / "sample_image.jpg", quality=92)

# Audio: 3 s synthetic harmonic tone (16 kHz mono WAV), amplitude-modulated
# so voice-activity and spectral features have something real to measure.
sr, seconds = 16000, 3
t = np.arange(sr * seconds) / sr
envelope = 0.6 + 0.4 * np.sin(2 * math.pi * 2 * t)
x = envelope * (
    0.45 * np.sin(2 * math.pi * 140 * t)
    + 0.20 * np.sin(2 * math.pi * 280 * t)
    + 0.08 * np.sin(2 * math.pi * 420 * t)
)
x = np.clip(x, -1, 1)
with wave.open(str(samples / "sample_audio.wav"), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes((x * 32767).astype("<i2").tobytes())

# Video: 3 s ffmpeg test pattern with a 220 Hz tone (real container,
# real frames and audio track, generated entirely offline).
subprocess.run(
    [
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", "testsrc=duration=3:size=320x240:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=3",
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac", str(samples / "sample_video.mp4"),
    ],
    check=True,
)
for name in ("sample_image.jpg", "sample_audio.wav", "sample_video.mp4"):
    p = samples / name
    print(f"  {p} ({p.stat().st_size} bytes)")
PYEOF

echo "== 2/3 Running CLI analysis (image / audio / video) =="
"$PYTHON" -m opendeepfake.cli analyze image "$SAMPLES/sample_image.jpg" \
  --heatmap-dir "$REPORTS" --out "$REPORTS/image_report.json" >/dev/null
echo "  image  -> $REPORTS/image_report.json (+ heatmap.png)"
"$PYTHON" -m opendeepfake.cli analyze audio "$SAMPLES/sample_audio.wav" \
  --out "$REPORTS/audio_report.json" >/dev/null
echo "  audio  -> $REPORTS/audio_report.json"
"$PYTHON" -m opendeepfake.cli analyze video "$SAMPLES/sample_video.mp4" \
  --fps 1 --out "$REPORTS/video_report.json" \
  --pdf "$REPORTS/video_report.pdf" >/dev/null
echo "  video  -> $REPORTS/video_report.json (+ video_report.pdf)"

echo "== 3/3 Validating reports and printing summary =="
"$PYTHON" - "$REPORTS" <<'PYEOF'
import json
import sys
from pathlib import Path

reports = Path(sys.argv[1])
categories = {
    "LIKELY_AUTHENTIC", "POTENTIALLY_MANIPULATED",
    "INCONCLUSIVE", "INSUFFICIENT_EVIDENCE",
}
expected = {
    "image_report.json": ("image", {"image"}),
    "audio_report.json": ("audio", {"audio"}),
    "video_report.json": ("video", {"video", "audio", "audio_visual"}),
}
for filename, (media_type, modules) in expected.items():
    report = json.loads((reports / filename).read_text())
    assert report["media_type"] == media_type, (filename, report["media_type"])
    assert report["overall_assessment"] in categories, report["overall_assessment"]
    assert modules <= set(report["modules"]), (filename, sorted(report["modules"]))
    assert len(report["file_hash"]) == 64, filename
    assert report["fusion"]["assessment"] == report["overall_assessment"]
    assert report["disclaimer"], filename
    score = report["fusion"].get("score")
    score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "n/a"
    weighted = report["fusion"].get("weighted_score")
    weighted_text = f"{weighted:.3f}" if isinstance(weighted, (int, float)) else "n/a"
    module_scores = ",".join(
        f"{name}={m['score']:.3f}" if isinstance(m.get("score"), (int, float))
        else f"{name}=n/a"
        for name, m in sorted(report["modules"].items())
    )
    print(
        f"  {media_type:<6} assessment={report['overall_assessment']:<26} "
        f"fusion_score={score_text} weighted={weighted_text} {module_scores}"
    )
assert (reports / "heatmap.png").is_file(), "heatmap.png missing"
assert (reports / "video_report.pdf").read_bytes().startswith(b"%PDF"), "bad PDF"
print("demo-ok: image/audio/video analysed locally; reports validated.")
print("Note: synthetic fixtures only - scores are pipeline evidence, not accuracy.")
PYEOF
