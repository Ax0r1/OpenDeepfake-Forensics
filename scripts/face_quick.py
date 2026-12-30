#!/usr/bin/env python3
"""One-command face-model check (CPU, no torch, no network).

PowerShell, from the repository root:

    python scripts\\face_quick.py

What it does, in order:
1. If a licensed dataset folder is found (``data\\faceforensics++``,
   ``data\\celeb-df``, ``Celeb-DF-v2`` and similar, or ``--data PATH``),
   it evaluates the bundled face checkpoint on it: frames are sampled
   per video, faces localised, canonical 256x256 crops scored, and
   per-video metrics reported (headline) with bootstrap CI and
   per-method AUC. The default licensed run is strictly bounded:
   at most 60 videos x 12 frames (720 frames scored), a few minutes
   on CPU, never a full-dataset scan; only an explicit --full flag
   lifts the cap. FaceForensics++ is split 60/20/20 by source video
   (the train partition is counted but never trained on here; the
   headline is the eval partition at the frozen checkpoint
   threshold). Celeb-DF is treated as sealed eval-only: no training,
   no threshold tuning, ever.
2. Otherwise it evaluates the bundled held-out sample
   (``samples/face_sample``: openly licensed still faces whose
   identities were excluded from all training/selection) and prints
   per-protocol AUC/EER/accuracy plus runtime. This shows a real
   face result in minutes with no dataset download.

Exit codes: 0 = completed with scored faces; 2 = usage/data problem;
3 = missing checkpoint/decoder; 4 = no face could be scored.
On failure no results file is written. Existing results files are
never overwritten (a timestamped sibling is written instead).
Output is ASCII only. No media leaves this machine.
"""
from __future__ import annotations
import argparse, base64, csv, hashlib, json, random, shutil, subprocess
import sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DISCOVERY = ["data/faceforensics++", "data/FaceForensics++", "data/faceforensics",
             "data/celeb-df", "data/Celeb-DF-v2", "data/celeb_df_v2",
             "FaceForensics++", "faceforensics++", "Celeb-DF-v2", "celeb-df"]


def log(msg=""):
    print(msg, flush=True)


def auc(y, s):
    pairs = sorted(zip(s, y))
    pos = sum(y); neg = len(y) - pos
    if pos == 0 or neg == 0:
        return None
    rank_sum = 0.0; i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        rank_sum += avg_rank * sum(p[1] for p in pairs[i:j + 1])
        i = j + 1
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def eer(y, s):
    if not y or sum(y) in (0, len(y)):
        return None
    best = (2.0, None)
    for t in sorted(set(s)):
        fpr = sum(1 for a, b in zip(y, s) if a == 0 and b >= t) / max(len(y) - sum(y), 1)
        fnr = sum(1 for a, b in zip(y, s) if a == 1 and b < t) / max(sum(y), 1)
        if abs(fpr - fnr) < best[0]:
            best = (abs(fpr - fnr), (fpr + fnr) / 2)
    return best[1]


def metric_block(y, s, thr):
    if not y:
        return {"n": 0}
    pred = [1 if v >= thr else 0 for v in s]
    tp = sum(1 for a, b in zip(y, pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y, pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y, pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y, pred) if a == 1 and b == 0)
    a, e = auc(y, s), eer(y, s)
    return {"n": len(y), "n_fake": int(sum(y)), "n_real": int(len(y) - sum(y)),
            "auc": round(a, 4) if a is not None else None,
            "eer": round(e, 4) if e is not None else None,
            "acc_at_threshold": round((tp + tn) / len(y), 4),
            "bal_acc_at_threshold": round(0.5 * (tp / max(tp + fn, 1)
                                                  + tn / max(tn + fp, 1)), 4),
            "tpr": round(tp / max(tp + fn, 1), 4),
            "tnr": round(tn / max(tn + fp, 1), 4)}


def bootstrap_auc_ci(y, s, rounds=500, seed=42):
    if len(y) < 8 or sum(y) in (0, len(y)):
        return None
    rng = random.Random(seed); vals = []
    idx = list(range(len(y)))
    for _ in range(rounds):
        sample = [rng.choice(idx) for _ in idx]
        yy = [y[i] for i in sample]; ss = [s[i] for i in sample]
        a = auc(yy, ss)
        if a is not None:
            vals.append(a)
    if not vals:
        return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4),
            round(vals[min(len(vals) - 1, int(0.975 * len(vals)))], 4)]


def fmt(m):
    if not m or m.get("n", 0) == 0:
        return "n=0"
    return (f"n={m['n']} (fake {m['n_fake']} / real {m['n_real']}) "
            f"AUC={m['auc']} EER={m['eer']} acc={m['acc_at_threshold']} "
            f"bal_acc={m['bal_acc_at_threshold']} TPR={m['tpr']} TNR={m['tnr']}")


def write_results(payload, out_arg):
    out = Path(out_arg) if out_arg else ROOT / "benchmarks" / "face_quick_results.json"
    if out.exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out = out.with_name(f"{out.stem}_{stamp}{out.suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(out)
    return out


# ------------------------------------------------------------- sample mode
def run_sample(ck, args, started):
    sample_dir = ROOT / "samples" / "face_sample"
    manifest = sample_dir / "manifest.csv"
    if not manifest.is_file():
        log(f"ERROR: bundled sample not found at {sample_dir}")
        return 2, None
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    if not rows:
        log("ERROR: bundled sample manifest is empty")
        return 2, None
    from opendeepfake.detectors.image import analyze_image
    thr = ck.get("dev_threshold") or 0.5
    log(f"Bundled held-out sample: {len(rows)} images "
        f"(identities excluded from training/selection)")
    log(f"Checkpoint: {ck.get('model')}  dev_threshold={thr}")
    # The sample JPEGs also ship base64-encoded in sample_images.json
    # so they survive text-only repository pushes; decode any missing
    # image to a temp folder and verify its SHA-256 before scoring.
    paths = {}
    bundle = None
    tmp = None
    for r in rows:
        path = sample_dir / r["path"]
        if path.is_file():
            paths[r["path"]] = path
            continue
        if bundle is None:
            bundle_file = sample_dir / "sample_images.json"
            if not bundle_file.is_file():
                log(f"ERROR: sample image missing: {r['path']} "
                    f"(and no sample_images.json bundle)")
                return 2, None
            bundle = json.loads(bundle_file.read_text(encoding="utf-8"))["images"]
            tmp = tempfile.TemporaryDirectory(prefix="odf-face-sample-")
            log("Decoding bundled sample images from sample_images.json "
                "(base64, checksum-verified, local only)")
        entry = bundle.get(r["path"])
        if entry is None:
            log(f"ERROR: sample image missing from bundle: {r['path']}")
            return 2, None
        data = base64.b64decode(entry["base64"])
        if hashlib.sha256(data).hexdigest() != entry.get("sha256"):
            log(f"ERROR: sample image checksum mismatch: {r['path']}")
            return 2, None
        out_path = Path(tmp.name) / Path(r["path"]).name
        out_path.write_bytes(data)
        paths[r["path"]] = out_path
    scored = []
    for i, r in enumerate(rows, 1):
        path = paths[r["path"]]
        res = analyze_image(path)
        face = res.evidence.get("face_model") or {}
        scored.append({**r, "label": int(r["label"]),
                       "face_score": face.get("score"),
                       "face_found": bool(face.get("face_found")),
                       "eye_verified": bool(face.get("eye_verified"))})
        if i % 10 == 0 or i == len(rows):
            log(f"  {i}/{len(rows)} images, elapsed {time.time() - started:.1f}s")
    usable = [r for r in scored if r["face_score"] is not None]
    log(f"Face scored: {len(usable)}/{len(scored)} "
        f"(coverage {len(usable) / len(scored):.3f})")
    if not usable:
        log("ERROR: no face could be scored in the bundled sample")
        return 4, None
    protocols = {}
    real = [r for r in usable if r["label"] == 0]
    for name, fake_stratum in [("morph (FRLL real vs DiM morphs)", "morph"),
                               ("synthetic (FRLL real vs Syn-Vis headshots)", "synvis")]:
        fake = [r for r in usable if r["stratum"].startswith(fake_stratum)]
        if real and fake:
            y = [0] * len(real) + [1] * len(fake)
            s = [r["face_score"] for r in real + fake]
            protocols[name] = metric_block(y, s, thr)
            log(f"{name}: {fmt(protocols[name])}")
    per_stratum = {}
    for st in sorted({r["stratum"] for r in scored}):
        sel = [r for r in scored if r["stratum"] == st]
        ok = [r for r in sel if r["face_score"] is not None]
        per_stratum[st] = {
            "n": len(sel), "scored": len(ok),
            "mean_face_score": (round(sum(r["face_score"] for r in ok) / len(ok), 4)
                                if ok else None),
            "acc_at_threshold": (round(sum(1 for r in ok
                                           if (r["face_score"] >= thr) == bool(r["label"]))
                                       / len(ok), 4) if ok else None)}
        log(f"  stratum {st}: scored {len(ok)}/{len(sel)} "
            f"mean_score={per_stratum[st]['mean_face_score']} "
            f"acc={per_stratum[st]['acc_at_threshold']}")
    log("Note: still-face morph/synthetic sample only. This is not a "
        "FaceForensics++/Celeb-DF face-swap video benchmark.")
    payload = {"mode": "bundled_sample", "model": ck.get("model"),
               "dev_threshold": thr, "runtime_s": round(time.time() - started, 2),
               "coverage": round(len(usable) / len(scored), 4),
               "protocols": protocols, "per_stratum": per_stratum,
               "limits": "Held-out still faces (morph/synthetic); identities "
                         "excluded from training. Not face-swap video proof."}
    return 0, payload


# ----------------------------------------------------------- licensed mode
def discover(root_arg):
    if root_arg:
        p = Path(root_arg)
        return p if p.exists() else None
    for cand in DISCOVERY:
        for base in (ROOT, Path.cwd()):
            p = base / cand
            if p.is_dir():
                return p
    return None


def collect_items(root):
    """Return (items, layout). Item: path,label,group,method."""
    root = Path(root)
    # Celeb-DF layout
    celeb_real = [d for d in (root / "Celeb-real", root / "YouTube-real") if d.is_dir()]
    celeb_fake = root / "Celeb-synthesis"
    if celeb_real and celeb_fake.is_dir():
        items = []
        for d in celeb_real:
            for f in sorted(d.glob("*.mp4")):
                items.append({"path": f, "label": 0, "group": f.stem, "method": "real"})
        for f in sorted(celeb_fake.glob("*.mp4")):
            items.append({"path": f, "label": 1, "group": f.stem.split("_")[0],
                          "method": "celeb_synthesis"})
        return items, "celeb-df"
    # FaceForensics++ layout (any compression level folder)
    orig = sorted(root.glob("original_sequences/*/c*/videos"))
    manip = sorted(root.glob("manipulated_sequences/*/c*/videos"))
    if orig and manip:
        items = []
        for d in orig[:1]:
            for f in sorted(d.glob("*.mp4")):
                items.append({"path": f, "label": 0, "group": f.stem, "method": "real"})
        seen_methods = set()
        for d in manip:
            method = d.parents[1].name
            if method in seen_methods:
                continue
            seen_methods.add(method)
            for f in sorted(d.glob("*.mp4")):
                items.append({"path": f, "label": 1,
                              "group": f.stem.split("_")[0], "method": method})
        return items, "faceforensics++"
    # Generic manifest
    for name in ("manifest.csv", "samples.csv"):
        mf = root / name
        if mf.is_file():
            items = []
            for r in csv.DictReader(mf.open(encoding="utf-8")):
                items.append({"path": root / r["path"], "label": int(r["label"]),
                              "group": r.get("group") or Path(r["path"]).stem,
                              "method": r.get("method") or ("fake" if int(r["label"]) else "real")})
            return items, "manifest"
    # Generic real/fake folders (images or videos)
    items = []
    for label, names in [(0, ("real", "original", "authentic")),
                         (1, ("fake", "manipulated", "synthesis"))]:
        for name in names:
            d = root / name
            if d.is_dir():
                for f in sorted(d.rglob("*")):
                    if f.suffix.lower() in VIDEO_EXTS | IMAGE_EXTS:
                        items.append({"path": f, "label": label,
                                      "group": f.stem.split("_")[0],
                                      "method": "real" if label == 0 else "fake"})
    if items:
        return items, "generic"
    return [], "unknown"


def split_of(group):
    f = int(hashlib.sha256(("facequick" + str(group)).encode()).hexdigest()[:8], 16) / 2**32
    return "train" if f < 0.6 else ("dev" if f < 0.8 else "eval")


def video_frames(path, max_frames):
    """Yield RGB arrays sampled evenly. OpenCV first, ffmpeg fallback."""
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise RuntimeError("opencv could not open video")
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 0:
                wanted = sorted({int(i * total / max_frames) for i in range(max_frames)})
            else:
                wanted = list(range(0, max_frames * 25, 25))
            frames = []
            for pos in wanted:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                ok, frame = cap.read()
                if ok:
                    frames.append(frame[:, :, ::-1].astype(float))
            if frames:
                return frames
            raise RuntimeError("opencv decoded no frames")
        finally:
            cap.release()
    except ImportError:
        pass
    if not shutil.which("ffmpeg"):
        raise RuntimeError("no video decoder: install opencv-python (ml extra) "
                           "or ffmpeg, then re-run")
    with tempfile.TemporaryDirectory(prefix="odf-facequick-") as td:
        pattern = str(Path(td) / "f_%04d.png")
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path),
                            "-vf", "fps=1,scale='min(960,iw)':-2",
                            "-frames:v", str(max_frames), pattern],
                           capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {r.stderr[:200]}")
        from PIL import Image
        import numpy as np
        return [np.asarray(Image.open(p).convert("RGB")).astype(float)
                for p in sorted(Path(td).glob("f_*.png"))]


def score_item(item, ck, max_frames):
    from opendeepfake.face_forensics import analyze_face_rgb, load_rgb
    from opendeepfake.detectors.video import pool_face_scores
    path = Path(item["path"])
    if path.suffix.lower() in IMAGE_EXTS:
        frames = [load_rgb(path)]
    else:
        frames = video_frames(path, max_frames)
    face_scores = []
    for frame in frames:
        # Canonical 256x256 face crop happens inside face_features.
        out = analyze_face_rgb(frame, ck=ck)
        if out.get("score") is not None:
            face_scores.append(out["score"])
    return {"score": pool_face_scores(face_scores),
            "frames": len(frames), "face_frames": len(face_scores)}


def run_licensed(root, ck, args, started):
    items, layout = collect_items(root)
    if not items:
        log(f"ERROR: no recognised dataset layout under {root}")
        log("Expected FaceForensics++ (original_sequences/manipulated_sequences),")
        log("Celeb-DF (Celeb-real/Celeb-synthesis), manifest.csv, or real/ + fake/.")
        return 2, None
    thr = ck.get("dev_threshold") or 0.5
    log(f"Licensed dataset: {root}  layout={layout}  items={len(items)}")
    if not args.full:
        log(f"Bounded quick check: at most {args.max_videos} videos x "
            f"{args.frames_per_video} frames "
            f"({args.max_videos * args.frames_per_video} frames scored) - "
            f"a few minutes on CPU, never a full-dataset scan. "
            f"Use --full only if you explicitly want everything.")
    log(f"Checkpoint: {ck.get('model')}  frozen dev_threshold={thr}")
    if layout == "celeb-df":
        log("Celeb-DF is sealed eval-only here: no training, no threshold tuning.")
        for it in items:
            it["split"] = "eval"
    elif layout == "faceforensics++":
        for it in items:
            it["split"] = split_of(it["group"])
        counts = {s: sum(1 for i in items if i["split"] == s)
                  for s in ("train", "dev", "eval")}
        log(f"Source-video split 60/20/20: {counts} "
            "(train partition counted only, never trained on in this check)")
    else:
        # Generic/manifest sets are evaluated as-is (no training or
        # threshold tuning happens here, so no split is needed).
        for it in items:
            it["split"] = "eval"
    todo = [i for i in items if i["split"] in ("dev", "eval")]
    if not args.full and len(todo) > args.max_videos:
        # Balanced deterministic cap so the check finishes in minutes.
        todo_sorted = sorted(todo, key=lambda i: hashlib.sha256(
            str(i["path"]).encode()).hexdigest())
        by_key = {}
        for it in todo_sorted:
            by_key.setdefault((it["split"], it["method"]), []).append(it)
        capped = []
        while len(capped) < args.max_videos and any(by_key.values()):
            for key in sorted(by_key):
                if by_key[key] and len(capped) < args.max_videos:
                    capped.append(by_key[key].pop(0))
        log(f"Capped to {len(capped)} items for a quick check "
            f"(use --full for all {len(todo)} dev+eval items).")
        todo = capped
    results = []
    for n, it in enumerate(todo, 1):
        try:
            scored = score_item(it, ck, args.frames_per_video)
        except Exception as e:
            log(f"ERROR scoring {it['path']}: {type(e).__name__}: {e}")
            return 3, None
        results.append({**{k: it[k] for k in ("label", "group", "method", "split")},
                        "path": str(it["path"]), **scored})
        if n % 10 == 0 or n == len(todo):
            log(f"  {n}/{len(todo)} items, elapsed {time.time() - started:.1f}s")
    usable = [r for r in results if r["score"] is not None]
    coverage = len(usable) / max(len(results), 1)
    log(f"Items with a scored face: {len(usable)}/{len(results)} "
        f"(coverage {coverage:.3f})")
    if not usable:
        log("ERROR: no face could be scored; check the dataset path and frames")
        return 4, None
    payload = {"mode": "licensed", "layout": layout, "root": str(root),
               "model": ck.get("model"), "dev_threshold": thr,
               "runtime_s": round(time.time() - started, 2),
               "coverage": round(coverage, 4), "splits": {}}
    for split in ("dev", "eval"):
        sel = [r for r in usable if r["split"] == split]
        if not sel:
            continue
        y = [r["label"] for r in sel]; s = [r["score"] for r in sel]
        m = metric_block(y, s, thr)
        m["auc_bootstrap_ci95"] = bootstrap_auc_ci(y, s)
        payload["splits"][split] = m
        log(f"{split} per-video: {fmt(m)} AUC CI95={m['auc_bootstrap_ci95']}")
    # Per-method AUC on eval (method fakes vs eval reals).
    eval_rows = [r for r in usable if r["split"] == "eval"]
    reals = [r for r in eval_rows if r["label"] == 0]
    per_method = {}
    for method in sorted({r["method"] for r in eval_rows if r["label"] == 1}):
        fakes = [r for r in eval_rows if r["method"] == method]
        if reals and fakes:
            y = [0] * len(reals) + [1] * len(fakes)
            s = [r["score"] for r in reals + fakes]
            per_method[method] = metric_block(y, s, thr)
            log(f"  method {method}: {fmt(per_method[method])}")
    payload["per_method_eval"] = per_method
    payload["limits"] = ("Bundled still-face checkpoint evaluated as-is; "
                         "per-video pooled face scores. Not proof of "
                         "authenticity or manipulation.")
    return 0, payload


def main(argv=None):
    ap = argparse.ArgumentParser(description="One-command face-model check (CPU).")
    ap.add_argument("--data", default=None,
                    help="licensed dataset folder (FaceForensics++/Celeb-DF/generic)")
    ap.add_argument("--sample", action="store_true",
                    help="force the bundled held-out sample mode")
    ap.add_argument("--max-videos", type=int, default=60,
                    help="cap dev+eval items in licensed mode (default 60, "
                         "strictly bounded quick check)")
    ap.add_argument("--frames-per-video", type=int, default=12,
                    help="frames scored per video (default 12)")
    ap.add_argument("--full", action="store_true", help="no item cap")
    ap.add_argument("--out", default=None, help="results JSON path")
    ap.add_argument("--no-write", action="store_true", help="do not write results")
    args = ap.parse_args(argv)
    started = time.time()
    log("OpenDeepfake-Forensics face quick check (CPU, local only)")
    try:
        from opendeepfake.face_forensics import load_checkpoint
    except Exception as e:
        log(f"ERROR: cannot import face model code: {type(e).__name__}: {e}")
        log("Run from the repository root after: pip install -e .")
        return 3
    ck = load_checkpoint()
    if ck is None:
        log("ERROR: face checkpoint checkpoints/face_open_ensemble.json not found")
        return 3
    if args.sample:
        code, payload = run_sample(ck, args, started)
    else:
        root = discover(args.data)
        if args.data and root is None:
            log(f"ERROR: --data path does not exist: {args.data}")
            return 2
        if root is not None:
            code, payload = run_licensed(root, ck, args, started)
        else:
            log("No licensed dataset folder found; using bundled sample.")
            log("(Place FaceForensics++ at data\\faceforensics++ or Celeb-DF at")
            log(" data\\celeb-df, or pass --data PATH, for the video benchmark.)")
            code, payload = run_sample(ck, args, started)
    if code != 0 or payload is None:
        log("FAILED - no results file written.")
        return code
    log(f"Done in {time.time() - started:.1f}s")
    if not args.no_write:
        out = write_results(payload, args.out)
        log(f"Results written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
