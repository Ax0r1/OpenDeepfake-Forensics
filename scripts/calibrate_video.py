#!/usr/bin/env python3
"""Fit video-path calibration on DEV identities only.

The still-face model shifts toward "fake" on animated/compressed video
frames (heavy H.264 compression especially), so the raw pooled video
score false-flags genuine clips. This script builds the same simulated
video benchmark as scripts/video_quick.py but from the DEV FRLL
identities in data/face_open (disjoint from the bundled held-out
sample identities and from face-model training), then fits:
  - pooling choice among per-frame face-score variants (dev AUC), and
  - a Platt map on the pooled logit.
Output: checkpoints/video_calibration.json, loaded by
detectors.video.analyze_video when present. Synthetic-face family is
deliberately absent from calibration (unseen-family check in
video_quick). Simulation only; not Celeb-DF proof.
"""
from __future__ import annotations
import csv, json, math, os, sys, tempfile, time
from pathlib import Path
os.environ["ODF_VIDEO_CALIBRATION"] = "off"  # never calibrate on calibrated scores

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
from PIL import Image
from video_quick import build_clips, pool_variants, auc, eer

DEV_IDS = ['005', '018', '021', '022', '029', '031', '041', '068', '101',
           '105', '114', '121', '123', '137', '138', '140', '143', '173']


def dev_sample():
    data = ROOT / "data" / "face_open"
    rows = list(csv.DictReader(open(data / "manifest.csv")))
    out = []
    for ident in DEV_IDS:
        p = data / "real" / "frll_neutral_front" / f"{ident}_03.jpg"
        rgb = np.asarray(Image.open(p).convert("RGB").resize((256, 256)))
        out.append({"label": 0, "stratum": "frll_real", "identity": ident, "rgb": rgb})
    morph = [r for r in rows if "DiM" in r["source"]
             and all(i in DEV_IDS for i in r["identity"].split("+"))]
    by_alg = {}
    for r in morph:
        by_alg.setdefault(r["manipulation"], []).append(r)
    for alg, rs in sorted(by_alg.items()):
        for r in rs[:2]:
            rgb = np.asarray(Image.open(data / r["path"]).convert("RGB").resize((256, 256)))
            out.append({"label": 1, "stratum": "morph_" + alg.replace("diffusion_morph_", ""),
                        "identity": r["identity"], "rgb": rgb})
    return out


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def fit_platt(xs, ys):
    # Class-balanced: fake families outnumber real controls by design,
    # and an unweighted fit would shift every score toward fake.
    n1 = sum(ys); n0 = len(ys) - n1
    w = [len(ys) / (2 * n1) if y else len(ys) / (2 * n0) for y in ys]
    a, b = 1.0, 0.0
    for _ in range(2000):
        ga = gb = 0.0
        for x, y, wi in zip(xs, ys, w):
            p = 1 / (1 + math.exp(-max(-35, min(35, a * x + b))))
            ga += wi * (p - y) * x; gb += wi * (p - y)
        a -= 0.5 * ga / len(xs); b -= 0.5 * gb / len(xs)
    return a, b


def main():
    t0 = time.time()
    from opendeepfake.detectors.video import analyze_video
    cache = ROOT / "benchmarks" / "video_dev_scores.json"
    if cache.exists() and "--refresh" not in sys.argv:
        results = json.loads(cache.read_text())["clips"]
    else:
        sample = dev_sample()
        with tempfile.TemporaryDirectory(prefix="odf-vcal-") as td:
            clips = build_clips(sample, td)
            # build_clips adds synthetic only if present; dev has none.
            results = []
            for c in clips:
                r = analyze_video(c["path"], fps=2.0, max_frames=12)
                pf = r.evidence.get("per_frame", [])
                fs = [f["face_score"] for f in pf if f.get("face_score") is not None]
                results.append({**{k: c[k] for k in ("family", "label", "identity", "crf", "size")},
                                "raw_score": r.score, "pool_variants": pool_variants(fs),
                                "face_coverage": r.evidence.get("face_coverage"),
                                "temporal_flicker": r.evidence.get("temporal_flicker"),
                                "face_scores": fs,
                                "frame_qualities": [f.get("quality") for f in pf]})
        cache.write_text(json.dumps({"clips": results}, indent=2))
    labels = [r["label"] for r in results]
    pooling = {}
    for name in ["shipped_trimmed_logit", "mean_prob", "median", "q75", "trimmed_mean_prob"]:
        pairs = [(r["pool_variants"].get(name), r["label"]) for r in results
                 if r["pool_variants"].get(name) is not None]
        pooling[name] = round(auc([p[0] for p in pairs], [p[1] for p in pairs]), 4)
    best_pool = max(pooling, key=pooling.get)
    xs = [logit(r["pool_variants"][best_pool]) for r in results
          if r["pool_variants"].get(best_pool) is not None]
    ys = [r["label"] for r in results if r["pool_variants"].get(best_pool) is not None]
    a, b = fit_platt(xs, ys)
    cal = [1 / (1 + math.exp(-(a * x + b))) for x in xs]
    real = [s for s, y in zip(cal, ys) if y == 0]
    raw_real = [r["raw_score"] for r in results if r["label"] == 0]
    report = {
        "calibration": "video pooled face score, dev-identity simulation",
        "pooling": best_pool, "pooling_dev_auc": pooling,
        "platt_a": round(a, 6), "platt_b": round(b, 6),
        "dev_n": len(results),
        "dev_families": sorted({r["family"] for r in results}),
        "dev_auc_raw": round(auc([r["raw_score"] for r in results], labels), 4),
        "dev_auc_calibrated": round(auc(cal, ys), 4),
        "dev_eer_calibrated": round(eer(cal, ys), 4),
        "dev_real_fp_at_0.5_raw": f"{sum(s >= 0.5 for s in raw_real)}/{len(raw_real)}",
        "dev_real_fp_at_0.5_calibrated": f"{sum(s >= 0.5 for s in real)}/{len(real)}",
        "provenance": "DEV FRLL identities (18) disjoint from bundled sample "
                      "identities and face training; same simulation protocol "
                      "as scripts/video_quick.py; synthetic family absent.",
        "limits": "Simulation calibration; not Celeb-DF/FaceForensics++ proof. "
                  "Recalibrate on licensed video when available.",
        "runtime_s": round(time.time() - t0, 1),
    }
    out = ROOT / "checkpoints" / "video_calibration.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
