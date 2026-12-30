#!/usr/bin/env python3
"""Bounded video-path benchmark without any licensed dataset download.

Builds short clips from the bundled held-out face sample (CC-licensed,
see samples/face_sample/ATTRIBUTION.md; identities excluded from face
model training/selection) and scores them through the program's real
video path (detectors.video.analyze_video).

Manipulation families (simulation, labelled as such — this is NOT
Celeb-DF and not real face-swap proof):
  morph_anim      diffusion-morph stills animated (pan/zoom/compression)
  synthetic_anim  synthetic-face stills animated
  blend_video     cross-identity centre-face alpha blend with temporal
                  flicker (self-blended video simulation)
  splice_video    cross-identity centre-face hard splice, small feather
Real controls get the identical animation/compression treatment.
Compression (H.264 CRF 18/28/38) and output size (256/512) rotate
across clips. Pooling variants and an inconclusive band are measured
from the same per-frame scores; the shipped pooling only changes if
the pre-set rule in the report passes.

Also calibrates the AV lip-sync DSP channel on constructed clips with
known audio shifts (genuine vs time-shifted), including a leading
silence variant to verify silence trimming. That calibrates offset
detection only, not deepfake detection.

Usage: python scripts/video_quick.py [--out benchmarks/video_sim_results.json]
Runtime: about a minute on CPU, no download, no GPU.
"""
from __future__ import annotations
import argparse, base64, csv, hashlib, io, json, math, shutil, subprocess
import sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

FPS_GEN = 10
DURATION_S = 3.0
N_FRAMES = int(FPS_GEN * DURATION_S)
CRFS = [18, 28, 38]
SIZES = [256, 512]


def load_sample():
    """Return list of dicts {label, stratum, identity, rgb}."""
    sdir = ROOT / "samples" / "face_sample"
    rows = list(csv.DictReader(open(sdir / "manifest.csv")))
    packed = {}
    pj = sdir / "sample_images.json"
    if pj.exists():
        data = json.loads(pj.read_text())
        items = data["images"] if isinstance(data, dict) else data
        if isinstance(items, dict):
            packed = dict(items)
        else:
            for it in items:
                packed[it["path"]] = it
    out = []
    for r in rows:
        p = sdir / r["path"]
        if p.exists():
            raw = p.read_bytes()
        elif r["path"] in packed:
            raw = base64.b64decode(packed[r["path"]]["base64"])
            sha = hashlib.sha256(raw).hexdigest()
            if packed[r["path"]].get("sha256") not in (None, sha):
                raise RuntimeError(f"checksum mismatch {r['path']}")
        else:
            raise RuntimeError(f"sample image missing: {r['path']}")
        rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
        out.append({"label": int(r["label"]), "stratum": r["stratum"],
                    "identity": r["identity"], "rgb": rgb})
    return out


def animate(rgb, t, rng_phase=0.0):
    """Pan/zoom + mild brightness drift, t in [0,1]."""
    h, w = rgb.shape[:2]
    zoom = 1.0 + 0.08 * t
    cw, ch = int(w / zoom), int(h / zoom)
    x0 = int((w - cw) * (0.5 + 0.25 * math.sin(2 * math.pi * t + rng_phase)))
    y0 = int((h - ch) * (0.5 + 0.25 * math.cos(2 * math.pi * t + rng_phase)))
    crop = Image.fromarray(rgb[y0:y0 + ch, x0:x0 + cw]).resize((w, h), Image.BILINEAR)
    arr = np.asarray(crop).astype(np.float64)
    arr *= 1.0 + 0.03 * math.sin(2 * math.pi * t * 2 + rng_phase)
    return np.clip(arr, 0, 255).astype(np.uint8)


def blend_frame(base, donor, alpha, feather, flicker=0.0):
    h, w = base.shape[:2]
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    d.ellipse([w * 0.22, h * 0.08, w * 0.78, h * 0.92], fill=255)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    m = (np.asarray(mask).astype(np.float64) / 255.0)[..., None]
    a = min(1.0, max(0.0, alpha + flicker))
    out = base.astype(np.float64) * (1 - m * a) + donor.astype(np.float64) * (m * a)
    return np.clip(out, 0, 255).astype(np.uint8)


def write_clip(frames, path, crf, size):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required to build the video sample")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{frames[0].shape[1]}x{frames[0].shape[0]}", "-r", str(FPS_GEN),
           "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", str(crf), "-vf", f"scale={size}:{size}", str(path)]
    p = subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames),
                       capture_output=True, timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr[:300]!r}")


def build_clips(sample, td):
    real = [s for s in sample if s["stratum"] == "frll_real"]
    # one neutral per identity for real controls (first occurrence)
    seen, real_id = set(), []
    for s in real:
        if s["identity"] not in seen:
            seen.add(s["identity"]); real_id.append(s)
    morph = [s for s in sample if s["stratum"].startswith("morph_")]
    synth = [s for s in sample if s["stratum"] == "synvis_fake"]
    clips = []  # (family, label, identity, frames)
    for i, s in enumerate(real_id):
        clips.append(("real", 0, s["identity"],
                      [animate(s["rgb"], t / (N_FRAMES - 1), i) for t in range(N_FRAMES)]))
    # morph: 2 per algorithm stratum -> 12
    by_stratum = {}
    for s in morph:
        by_stratum.setdefault(s["stratum"], []).append(s)
    morph_sel = [s for v in by_stratum.values() for s in v[:2]]
    for i, s in enumerate(morph_sel):
        clips.append(("morph_anim", 1, s["identity"],
                      [animate(s["rgb"], t / (N_FRAMES - 1), i + 1) for t in range(N_FRAMES)]))
    for i, s in enumerate(synth[:12]):
        clips.append(("synthetic_anim", 1, s["identity"],
                      [animate(s["rgb"], t / (N_FRAMES - 1), i + 2) for t in range(N_FRAMES)]))
    n = len(real_id)
    for i in range(n):
        base, donor = real_id[i], real_id[(i + 5) % n]
        frames = []
        for t in range(N_FRAMES):
            tt = t / (N_FRAMES - 1)
            flick = 0.10 * math.sin(2 * math.pi * tt * 3 + i)
            frames.append(animate(blend_frame(base["rgb"], donor["rgb"], 0.75, 6, flick), tt, i))
        clips.append(("blend_video", 1, base["identity"] + "+" + donor["identity"], frames))
    for i in range(n):
        base, donor = real_id[i], real_id[(i + 7) % n]
        frames = [animate(blend_frame(base["rgb"], donor["rgb"], 1.0, 2), t / (N_FRAMES - 1), i + 3)
                  for t in range(N_FRAMES)]
        clips.append(("splice_video", 1, base["identity"] + "+" + donor["identity"], frames))
    paths = []
    for idx, (fam, label, ident, frames) in enumerate(clips):
        crf, size = CRFS[idx % 3], SIZES[idx % 2]
        p = Path(td) / f"{idx:03d}_{fam}.mp4"
        write_clip(frames, p, crf, size)
        paths.append({"family": fam, "label": label, "identity": ident,
                      "crf": crf, "size": size, "path": str(p)})
    return paths


def auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    return sum(1.0 if p > n else 0.5 if p == n else 0.0
               for p in pos for n in neg) / (len(pos) * len(neg))


def eer(scores, labels):
    ths = sorted(set(scores))
    best = (1.0, None)
    for th in ths:
        tpr = np.mean([s >= th for s, y in zip(scores, labels) if y == 1])
        fpr = np.mean([s >= th for s, y in zip(scores, labels) if y == 0])
        e = (abs(fpr - (1 - tpr)), (fpr + 1 - tpr) / 2)
        if e[0] < best[0]:
            best = e
    return best[1]


def pool_variants(face_scores):
    from opendeepfake.detectors.video import pool_face_scores
    if not face_scores:
        return {}
    s = np.array(face_scores)
    return {
        "shipped_trimmed_logit": pool_face_scores(face_scores),
        "mean_prob": float(s.mean()),
        "median": float(np.median(s)),
        "q75": float(np.quantile(s, 0.75)),
        "trimmed_mean_prob": float(np.sort(s)[1:-1].mean()) if len(s) > 2 else float(s.mean()),
    }


def av_calibration():
    """Constructed AV clips: mouth ROI darkening synced to speech bursts."""
    from opendeepfake.av_sync_channel import (analyze_series, calibration_records,
                                              fit_calibration, mouth_motion_series)
    rng = np.random.default_rng(20261230)
    sr, fps, dur = 16000, 25, 4.0
    sample = load_sample()
    face = next(s["rgb"] for s in sample if s["stratum"] == "frll_real")
    clips, meta = [], []
    for k in range(8):
        env = np.zeros(int(dur * fps))
        t = 0.3
        while t < dur - 0.4:
            length = rng.uniform(0.15, 0.45)
            i0, i1 = int(t * fps), int((t + length) * fps)
            env[i0:i1] = rng.uniform(0.5, 1.0) * np.hanning(max(i1 - i0, 2))[:i1 - i0]
            t += length + rng.uniform(0.1, 0.35)
        audio = np.zeros(int(dur * sr))
        for i, e in enumerate(env):
            seg = slice(int(i * sr / fps), int((i + 1) * sr / fps))
            tt = np.arange(seg.stop - seg.start) / sr
            audio[seg] = e * 0.5 * np.sin(2 * np.pi * (140 + 40 * k) * tt) * rng.normal(1, 0.05, len(tt))
        gray = []
        base = np.asarray(Image.fromarray(face).convert("L").resize((128, 128))).astype(np.float64)
        for e in env:
            fr = base.copy()
            fr[78:105, 45:83] *= (1 - 0.55 * e)  # mouth opens -> darker ROI
            gray.append(fr + rng.normal(0, 1.5, fr.shape))
        motion = mouth_motion_series(gray)
        clips.append((audio, sr, motion, fps))
        meta.append({"clip": k})
    records = calibration_records(clips, shifts_s=(0.24, 0.40, -0.24))
    calib = fit_calibration(records)
    # offset recovery + silence-prefix behaviour on clip 0
    from opendeepfake.av_sync_channel import shift_audio
    audio, _, motion, _ = clips[0]
    recovery = {}
    for shift in (0.0, 0.12, 0.24, 0.40, -0.24):
        r = analyze_series(shift_audio(audio, sr, shift), sr, motion, fps,
                           calibration=calib if calib.get("status") == "FITTED" else None)
        recovery[str(shift)] = {"verdict": r["evidence"]["verdict"],
                                "offset_s": r["evidence"]["offset_s"],
                                "score": r["score"]}
    pad = np.concatenate([np.zeros(int(0.8 * sr)), audio])
    motion_pad = np.concatenate([np.zeros(int(0.8 * fps)), motion])
    r = analyze_series(pad, sr, motion_pad, fps,
                       calibration=calib if calib.get("status") == "FITTED" else None)
    silence = {"verdict": r["evidence"]["verdict"], "offset_s": r["evidence"]["offset_s"],
               "score": r["score"], "trim": r["evidence"].get("silence_trim")}
    return {"constructed_clips": len(clips), "calibration": calib,
            "offset_recovery_clip0": recovery, "leading_silence_0.8s": silence,
            "limits": "Constructed mouth-motion/audio clips; calibrates offset "
                      "detection only. Not real speech, not deepfake proof; "
                      "real-clip calibration still requires licensed AV data."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "video_sim_results.json"))
    args = ap.parse_args()
    t0 = time.time()
    from opendeepfake.detectors.video import analyze_video
    sample = load_sample()
    print("OpenDeepfake-Forensics video quick check (CPU, local only, no download)")
    print("Simulation benchmark from the bundled held-out CC-licensed face sample.")
    print("This is NOT Celeb-DF and not real face-swap proof; see report limits.")
    with tempfile.TemporaryDirectory(prefix="odf-video-") as td:
        clips = build_clips(sample, td)
        print(f"Built {len(clips)} clips "
              f"({sum(c['label']==0 for c in clips)} real / "
              f"{sum(c['label']==1 for c in clips)} manipulated, 4 families)")
        results = []
        for c in clips:
            r = analyze_video(c["path"], fps=2.0, max_frames=12)
            pf = r.evidence.get("per_frame", [])
            face_scores = [f["face_score"] for f in pf if f.get("face_score") is not None]
            results.append({**{k: c[k] for k in ("family", "label", "identity", "crf", "size")},
                            "score": r.score, "confidence": r.confidence,
                            "face_coverage": r.evidence.get("face_coverage"),
                            "pooled_face_score": r.evidence.get("pooled_face_score"),
                            "temporal_flicker": r.evidence.get("temporal_flicker"),
                            "pool_variants": pool_variants(face_scores), "face_scores": face_scores,
                            "frame_qualities": [f.get("quality") for f in pf],
                            "frame_scores": [f.get("score") for f in pf]})
    real_scores = [r["score"] for r in results if r["label"] == 0]
    families = {}
    for fam in sorted({r["family"] for r in results if r["label"] == 1}):
        fs = [r["score"] for r in results if r["family"] == fam]
        scores, labels = fs + real_scores, [1] * len(fs) + [0] * len(real_scores)
        families[fam] = {"n_fake": len(fs), "n_real": len(real_scores),
                         "auc": round(auc(scores, labels), 4),
                         "eer": round(eer(scores, labels), 4),
                         "fake_mean_score": round(float(np.mean(fs)), 4),
                         "detected_at_0.5": f"{sum(s >= 0.5 for s in fs)}/{len(fs)}"}
    all_scores = [r["score"] for r in results]
    all_labels = [r["label"] for r in results]
    overall = {"n": len(results), "auc": round(auc(all_scores, all_labels), 4),
               "eer": round(eer(all_scores, all_labels), 4),
               "real_mean_score": round(float(np.mean(real_scores)), 4),
               "real_false_positive_at_0.5": f"{sum(s >= 0.5 for s in real_scores)}/{len(real_scores)}",
               "mean_face_coverage": round(float(np.mean(
                   [r["face_coverage"] or 0 for r in results])), 4)}
    # Leave-one-family-out: each family judged alone = unseen-family view
    lofo = {fam: families[fam]["auc"] for fam in families}
    # Pooling variants (overall AUC from per-frame face scores)
    pooling = {}
    for name in ["shipped_trimmed_logit", "mean_prob", "median", "q75", "trimmed_mean_prob"]:
        ss = [r["pool_variants"].get(name) for r in results]
        pairs = [(s, r["label"]) for s, r in zip(ss, results) if s is not None]
        pooling[name] = round(auc([p[0] for p in pairs], [p[1] for p in pairs]), 4)
    # Inconclusive band 0.40-0.60 on shipped video score
    decided = [(r["score"], r["label"]) for r in results if not (0.40 <= r["score"] <= 0.60)]
    band = {"band": [0.40, 0.60],
            "inconclusive_rate": round(1 - len(decided) / len(results), 4),
            "decided_error_at_0.5": round(float(np.mean(
                [(s >= 0.5) != bool(y) for s, y in decided])), 4) if decided else None,
            "overall_error_at_0.5": round(float(np.mean(
                [(r["score"] >= 0.5) != bool(r["label"]) for r in results])), 4)}
    # Degradation slices
    degradation = {}
    for key in ("crf", "size"):
        for val in sorted({r[key] for r in results}):
            sub = [r for r in results if r[key] == val]
            if len({r["label"] for r in sub}) == 2:
                degradation[f"{key}={val}"] = {
                    "n": len(sub),
                    "auc": round(auc([r["score"] for r in sub],
                                     [r["label"] for r in sub]), 4)}
    print(f"\nOverall video simulation: AUC={overall['auc']} EER={overall['eer']} "
          f"real FP@0.5={overall['real_false_positive_at_0.5']} "
          f"face coverage={overall['mean_face_coverage']}")
    for fam, m in families.items():
        print(f"  {fam:16s} AUC={m['auc']} EER={m['eer']} detected@0.5={m['detected_at_0.5']}")
    print(f"Pooling AUCs: {pooling}")
    print(f"Inconclusive band: {band}")
    print(f"Degradation: {degradation}")
    av = av_calibration()
    print(f"\nAV calibration (constructed clips): {av['calibration']}")
    print(f"Offset recovery: {av['offset_recovery_clip0']}")
    print(f"Leading silence 0.8s: verdict={av['leading_silence_0.8s']['verdict']} "
          f"offset={av['leading_silence_0.8s']['offset_s']}")
    report = {
        "benchmark": "video simulation from bundled held-out CC-licensed still faces",
        "is_not": "Not Celeb-DF, not FaceForensics++, not real face-swap video; "
                  "manipulations are generated simulation (animated morph/synthetic "
                  "stills, cross-identity centre-face blend/splice with flicker).",
        "protocol": "Identities held out from face-model training/selection; real "
                    "controls receive identical animation/compression; H.264 CRF "
                    "18/28/38 and 256/512 px rotate across clips; scored through "
                    "detectors.video.analyze_video at 2 fps. Each manipulation "
                    "family also reported alone (leave-one-family-out view).",
        "overall": overall, "families": families,
        "leave_one_family_out_auc": lofo, "pooling_variant_auc": pooling,
        "inconclusive_band": band, "degradation": degradation,
        "av_calibration": av, "clips": results,
        "runtime_s": round(time.time() - t0, 1),
    }
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\nDone in {report['runtime_s']}s. Results written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
