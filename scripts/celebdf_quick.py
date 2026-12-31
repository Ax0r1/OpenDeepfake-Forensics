#!/usr/bin/env python3
"""Bounded sealed Celeb-DF evaluation through the REAL video path.

Unlike scripts/face_quick.py (still-face checkpoint only, pooled per
frame), this runs detectors.video.analyze_video: FF++ video head core
plus, when installed, the optional ensemble members (CLIP ViT-L/14,
DINOv2-Large, CommunityForensics, UnivFD head) — the configuration
that scored AUC 0.916 on the untouched FaceForensics++ benchmark.

Celeb-DF is sealed evaluation only: no training, no threshold tuning.
Threshold is the frozen 0.5 operating point; AUC/EER are reported as
measured. Default cap: 60 videos (30 real / 30 fake) x 12 frames.
Absent optional members are named plainly and the result is labelled
CORE (or the partial route actually applied), never full ensemble.

Usage: python scripts/celebdf_quick.py [--data data/celeb-df]
       [--max-videos 60] [--frames-per-video 12] [--full]
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CANDIDATES = ["data/celeb-df", "data/Celeb-DF-v2", "data/celeb_df_v2",
              "Celeb-DF-v2", "celeb-df"]


def find_root(arg):
    roots = [Path(arg)] if arg else [ROOT / c for c in CANDIDATES]
    for r in roots:
        if not r.is_dir():
            continue
        # Allow pointing at the parent of the extracted folder too.
        for base in [r] + [p for p in r.iterdir() if p.is_dir()]:
            real = [d for d in (base / "Celeb-real", base / "YouTube-real")
                    if d.is_dir()]
            fake = base / "Celeb-synthesis"
            if real and fake.is_dir():
                return base, real, fake
    return None, [], None


def collect(real_dirs, fake_dir, max_videos):
    real = sorted(p for d in real_dirs for p in d.glob("*.mp4"))
    fake = sorted(fake_dir.glob("*.mp4"))
    half = max_videos // 2
    items = ([(p, 0) for p in real[:half]] +
             [(p, 1) for p in fake[:max_videos - half]])
    return items, len(real), len(fake)


def member_status():
    status = {}
    try:
        import onnxruntime  # noqa: F401
        status["onnxruntime"] = "present"
    except Exception:
        status["onnxruntime"] = "ABSENT"
    checks = []
    try:
        from opendeepfake.ensemble_member import find_clip_model
        checks.append(("clip_vit_l14", find_clip_model()))
    except Exception:
        checks.append(("clip_vit_l14", None))
    try:
        from opendeepfake.dinov2_member import find_model as dino
        checks.append(("dinov2_large", dino()))
    except Exception:
        checks.append(("dinov2_large", None))
    try:
        from opendeepfake.community_forensics import find_model as cf
        checks.append(("communityforensics", cf()))
    except Exception:
        checks.append(("communityforensics", None))
    for name, path in checks:
        status[name] = "present" if path else "ABSENT"
    ens = ROOT / "checkpoints" / "video_ensemble.json"
    status["univfd_head"] = "present (ships in repo)" if ens.is_file() else "ABSENT"
    status["video_head_core"] = ("present" if
        (ROOT / "checkpoints" / "video_head.json").is_file() else "ABSENT")
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=None)
    ap.add_argument("--max-videos", type=int, default=60)
    ap.add_argument("--frames-per-video", type=int, default=12)
    ap.add_argument("--full", action="store_true", help="no video cap")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base, real_dirs, fake_dir = find_root(args.data)
    if base is None:
        print("ERROR: Celeb-DF layout not found (need Celeb-real/ or "
              "YouTube-real/ plus Celeb-synthesis/). Pass --data PATH.")
        return 2
    max_videos = 10 ** 9 if args.full else args.max_videos
    items, n_real, n_fake = collect(real_dirs, fake_dir, max_videos)
    status = member_status()
    full = all(status[k] == "present" for k in
               ("onnxruntime", "clip_vit_l14", "dinov2_large",
                "communityforensics"))
    print("OpenDeepfake-Forensics Celeb-DF sealed evaluation "
          "(real video path, local only)")
    print(f"Dataset: {base}  real={n_real} fake={n_fake}  "
          f"scoring {len(items)} videos x {args.frames_per_video} frames")
    print("Celeb-DF is sealed eval-only: no training, no threshold tuning.")
    for k, v in status.items():
        print(f"  member {k}: {v}")
    if not full:
        print("WARNING: optional ensemble members are ABSENT — this run "
              "is NOT the full 0.916 ensemble; result below is labelled "
              "by the route actually applied. Download them with: "
              "python scripts/download_checkpoints.py download all")

    from opendeepfake.detectors.video import analyze_video
    from opendeepfake.evaluation import roc_auc, eer
    t0 = time.time()
    rows = []
    for i, (path, label) in enumerate(items, 1):
        res = analyze_video(path, fps=1.0,
                            max_frames=args.frames_per_video)
        ev = res.evidence or {}
        rows.append({"file": path.name, "label": label,
                     "score": res.score,
                     "route": ev.get("video_head"),
                     "ensemble": ev.get("video_ensemble"),
                     "face_coverage": ev.get("face_coverage")})
        if i % 10 == 0 or i == len(items):
            print(f"  {i}/{len(items)} items, elapsed {time.time()-t0:.1f}s")

    scored = [r for r in rows if r["score"] is not None]
    scores = [r["score"] for r in scored]
    labels = [r["label"] for r in scored]
    routes = sorted({r["route"] for r in scored if r["route"]})
    label_name = ("FULL_ENSEMBLE" if any(r["ensemble"] == "APPLIED"
                                         for r in scored)
                  else "CORE/PARTIAL:" + ",".join(routes or ["none"]))
    thr = 0.5
    tp = sum(1 for s, l in zip(scores, labels) if l == 1 and s >= thr)
    fn = sum(1 for s, l in zip(scores, labels) if l == 1 and s < thr)
    tn = sum(1 for s, l in zip(scores, labels) if l == 0 and s < thr)
    fp = sum(1 for s, l in zip(scores, labels) if l == 0 and s >= thr)
    metrics = {}
    if len(set(labels)) == 2:
        metrics = {"auc": round(roc_auc(scores, labels), 4),
                   "eer": round(eer(scores, labels), 4),
                   "acc_at_0.5": round((tp + tn) / len(scores), 4),
                   "tpr_at_0.5": round(tp / (tp + fn), 4) if tp + fn else None,
                   "tnr_at_0.5": round(tn / (tn + fp), 4) if tn + fp else None}
    coverage = round(len(scored) / len(rows), 4) if rows else 0.0
    print(f"Configuration: {label_name}")
    print(f"Coverage: {len(scored)}/{len(rows)} ({coverage})  "
          f"fake={sum(labels)} real={len(labels)-sum(labels)}")
    print("Metrics:", json.dumps(metrics))
    print(f"Done in {time.time()-t0:.1f}s")
    payload = {"dataset": "Celeb-DF-v2 sealed evaluation",
               "configuration": label_name, "members": status,
               "videos": len(rows), "coverage": coverage,
               "frames_per_video": args.frames_per_video,
               "metrics": metrics, "rows": rows,
               "limits": "Sealed eval only; no training/tuning on "
                         "Celeb-DF. Bounded subset unless --full."}
    out = Path(args.out) if args.out else (
        ROOT / "benchmarks" /
        f"celebdf_quick_results_{time.strftime('%Y%m%d_%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"Results written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
