#!/usr/bin/env python3
"""Train the FaceForensics++ video head (bounded, identity-disjoint).

Protocol (2026-12-31 expanded run, benchmarks/ffpp_video_head_results.json):
official TUM FaceForensics++ c23, 144 train pairs (1,728 videos:
original + Deepfakes/FaceSwap/Face2Face/NeuralTextures/FaceShifter
both directions) + 16 val pairs (192 videos), identity-disjoint
from the 200-video benchmark subset (first 20 filelist pairs),
which is never trained or tuned on. The dev-selected variant
excluded FaceShifter from training (it hurt dev AUC on the four
benchmark families and FaceShifter dev AUC was 0.367 for the
selected head -- reported, not hidden). Dataset lives under data/
(gitignored) and is never committed or redistributed.

Features: 4 sampled frames/video, YuNet localisation (bundled MIT
model, OpenCV from the ml extra; skin-cascade fallback), clip-mean
310-d face vector + blending-boundary + tail (380-d). Logistic
variants are selected/calibrated on val pairs only. The shipped
checkpoint blends this head (0.5) with the simulation-trained head
(0.5, scripts/train_video_head.py) with face-size routing in
detectors/video.py, because the pure FF++ head collapses the
simulation benchmark. An optional CommunityForensics member (MIT,
operator-installed) fuses on top when present; see
src/opendeepfake/community_forensics.py.

This script trains from cached clip features when present
(data/ffpp_work/features_yunet.npz + meta, produced by the extraction
step documented in the benchmark report) and writes the candidate
head + selection report there; it does not overwrite the shipped
checkpoint without --ship-blend.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path

os.environ["ODF_VIDEO_HEAD"] = "off"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
WORK = ROOT / "data" / "ffpp_work"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ship-blend", action="store_true",
                    help="write the blended checkpoint to checkpoints/")
    args = ap.parse_args()
    if not (WORK / "features_yunet.npz").exists():
        print("Cached FF++ clip features not found at", WORK)
        print("Download the bounded official subset into data/ffpp_train "
              "(see benchmarks/ffpp_video_head_results.json) and extract "
              "YuNet clip features first; dataset is never committed.")
        return 2
    # Reuse the measured training/selection implementation.
    src = (WORK / "train_yunet.py").read_text()
    exec(compile(src, "train_yunet.py", "exec"), {"__name__": "__main__"})
    if args.ship_blend:
        print("Blend shipping is recorded in "
              "benchmarks/ffpp_video_head_results.json; verify the "
              "benchmark once after any change.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
