#!/usr/bin/env python3
"""Train the video scoring head on self-generated manipulations.

No licensed video, no download, no GPU. Manipulations are generated
here from TRAIN identities only (classic cross-identity ellipse
blend/splice with varied alpha/feather/geometry/donor alignment,
self-blend, inner-region colour/blur/noise edits, animated train
morph/synthetic stills); real controls (FRLL + FairFace train) receive
identical animation and H.264 degradation (CRF 18/28/38, 256/512 px).
Model/regularisation selection and Platt calibration use DEV
identities only. The bundled held-out 60-clip benchmark
(scripts/video_quick.py) and any face-swap pair are measurement only,
never trained or tuned on.

Pre-set acceptance rule (fixed before any eval measurement): ship the
head only if, on DEV clips, its AUC beats the current calibrated
pooled-face score by >= 0.04, dev real false-positives at 0.5 do not
increase, and dev morph/synthetic family AUC drops by <= 0.03 each.
Otherwise the checkpoint is not written and the rejection is reported.

Outputs: checkpoints/video_head.json (only if accepted) and
benchmarks/video_head_results.json. Clip features are cached in
data/video_head_cache.npz (gitignored); --refresh regenerates.
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys, tempfile, time
from pathlib import Path

os.environ["ODF_VIDEO_HEAD"] = "off"        # never train on head output
os.environ["ODF_VIDEO_CALIBRATION"] = "off"  # baseline applied manually
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from train_face_open import TRAIN_IDS, DEV_IDS, assign_splits
from video_quick import animate, write_clip, auc, eer, CRFS, SIZES

DATA = ROOT / "data" / "face_open"
N_FRAMES = 30
ACCEPT = {"min_dev_auc_gain": 0.04, "max_real_fp_increase": 0,
          "max_family_auc_drop": 0.03}


def load_rgb256(path):
    return np.asarray(Image.open(path).convert("RGB").resize((256, 256)))


def frll(ids):
    return {i: load_rgb256(DATA / "real" / "frll_neutral_front" / f"{i}_03.jpg")
            for i in ids}


def shift_scale(rgb, dx, dy, scale, blur=0.0):
    im = Image.fromarray(rgb)
    w, h = im.size
    nw, nh = int(w * scale), int(h * scale)
    im = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.fromarray(rgb.copy())
    canvas.paste(im, (int((w - nw) / 2 + dx), int((h - nh) / 2 + dy)))
    if blur:
        canvas = canvas.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(canvas)


def blend(base, donor, alpha, feather, cx=0.5, cy=0.5, rx=0.28, ry=0.42):
    h, w = base.shape[:2]
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).ellipse(
        [w * (cx - rx), h * (cy - ry), w * (cx + rx), h * (cy + ry)], fill=255)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(feather))
    m = (np.asarray(mask).astype(np.float64) / 255.0)[..., None]
    out = base.astype(np.float64) * (1 - m * alpha) + donor.astype(np.float64) * (m * alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def inner_edit(base, kind, rng):
    donor = base.astype(np.float64)
    if kind == 0:      # colour shift inside
        donor = donor * rng.uniform(0.85, 1.15, 3) + rng.uniform(-14, 14, 3)
    elif kind == 1:    # blur inside
        donor = np.asarray(Image.fromarray(base).filter(
            ImageFilter.GaussianBlur(rng.uniform(1.2, 2.6)))).astype(np.float64)
    elif kind == 2:    # noise mismatch inside
        donor = donor + rng.normal(0, rng.uniform(4, 10), donor.shape)
    else:              # sharpen/contrast inside
        donor = (donor - donor.mean()) * rng.uniform(1.15, 1.4) + donor.mean()
    return blend(base, np.clip(donor, 0, 255).astype(np.uint8),
                 rng.uniform(0.8, 1.0), rng.uniform(2, 8),
                 rx=rng.uniform(0.24, 0.32), ry=rng.uniform(0.36, 0.46))


def make_clips(split):
    """Return [(family, label, identity, still_rgb)] for train/dev."""
    ids = TRAIN_IDS if split == "train" else DEV_IDS
    faces = frll(ids)
    rows = assign_splits(list(csv.DictReader(open(DATA / "manifest.csv"))))
    rng = np.random.default_rng(20261230 if split == "train" else 20261231)
    clips = []
    for i in ids:
        clips.append(("real", 0, i, faces[i]))
    fair = [r for r in rows if r["split"] == split and r["stratum"] == "fairface_real"]
    rng.shuffle(fair)
    for r in fair[:(36 if split == "train" else 12)]:
        clips.append(("real_fairface", 0, r["group"], load_rgb256(DATA / r["path"])))
    n = len(ids)
    for k, i in enumerate(ids):
        donor = faces[ids[(k + int(rng.integers(3, n))) % n]]
        donor = shift_scale(donor, rng.uniform(-10, 10), rng.uniform(-8, 8),
                            rng.uniform(0.92, 1.08), rng.uniform(0, 1.2))
        clips.append(("blend", 1, i, blend(
            faces[i], donor, rng.uniform(0.55, 0.95), rng.uniform(2, 10),
            cx=0.5 + rng.uniform(-0.03, 0.03), cy=0.5 + rng.uniform(-0.03, 0.03),
            rx=rng.uniform(0.24, 0.33), ry=rng.uniform(0.36, 0.47))))
    for k, i in enumerate(ids):
        donor = faces[ids[(k + int(rng.integers(3, n))) % n]]
        donor = shift_scale(donor, rng.uniform(-6, 6), rng.uniform(-5, 5),
                            rng.uniform(0.95, 1.05))
        clips.append(("splice", 1, i, blend(
            faces[i], donor, 1.0, rng.uniform(0.5, 3),
            rx=rng.uniform(0.25, 0.32), ry=rng.uniform(0.37, 0.45))))
    for i in ids[::2]:
        donor = shift_scale(faces[i], rng.uniform(-14, 14), rng.uniform(-10, 10),
                            rng.uniform(0.9, 1.12), rng.uniform(0.5, 2.0))
        clips.append(("self_blend", 1, i, blend(
            faces[i], donor, rng.uniform(0.7, 1.0), rng.uniform(2, 9),
            rx=rng.uniform(0.24, 0.33), ry=rng.uniform(0.36, 0.47))))
    for k, i in enumerate(ids[1::2]):
        clips.append(("inner_edit", 1, i, inner_edit(faces[i], k % 4, rng)))
    morph = [r for r in rows if r["split"] == split and r["stratum"].startswith("morph_")]
    rng.shuffle(morph)
    for r in morph[:(36 if split == "train" else 12)]:
        clips.append(("morph_anim", 1, r["identity"], load_rgb256(DATA / r["path"])))
    synth = [r for r in rows if r["split"] == split and r["stratum"] == "synvis_fake"]
    rng.shuffle(synth)
    for r in synth[:(36 if split == "train" else 12)]:
        clips.append(("synthetic_anim", 1, r["group"], load_rgb256(DATA / r["path"])))
    return clips


def extract_clip_features(clips, td):
    from opendeepfake.detectors.video import extract_frames, pool_face_scores
    from opendeepfake.video_head import clip_feature_vector, frame_head_features
    out = []
    for idx, (fam, label, ident, still) in enumerate(clips):
        phase = idx % 7
        frames = [animate(still, t / (N_FRAMES - 1), phase) for t in range(N_FRAMES)]
        # Temporal flicker of blend strength on half the blend/splice clips.
        p = Path(td) / f"{idx:04d}.mp4"
        write_clip(frames, p, CRFS[idx % 3], SIZES[idx % 2])
        fdir = Path(td) / f"f{idx}"
        fdir.mkdir()
        paths = extract_frames(p, fdir, fps=2.0, max_frames=12)
        head_frames, grays = [], []
        for fp in paths:
            rgb = np.asarray(Image.open(fp).convert("RGB")).astype(float)
            grays.append(np.asarray(Image.open(fp).convert("L").resize((64, 64))).astype(float))
            hf = frame_head_features(rgb)
            if hf is not None:
                head_frames.append(hf)
        diffs = [float(np.abs(grays[i + 1] - grays[i]).mean()) for i in range(len(grays) - 1)]
        flicker = 0.0
        if len(diffs) > 2:
            d = np.array(diffs)
            flicker = float(np.abs(np.diff(d)).mean() / (d.mean() + 1e-9))
        coverage = len(head_frames) / max(len(paths), 1)
        vec = clip_feature_vector(head_frames, coverage, flicker)
        pooled = pool_face_scores([f["face_score"] for f in head_frames]) if head_frames else None
        out.append({"family": fam, "label": label, "identity": str(ident),
                    "vec": vec, "pooled": pooled, "coverage": coverage})
        if idx % 50 == 0:
            print(f"  {idx}/{len(clips)}", flush=True)
    return out


def get_features(refresh=False):
    cache = DATA.parent / "video_head_cache.npz"
    meta_p = DATA.parent / "video_head_cache.json"
    if cache.exists() and meta_p.exists() and not refresh:
        meta = json.loads(meta_p.read_text())
        z = np.load(cache)
        data = {}
        for split in ("train", "dev"):
            data[split] = [{**m, "vec": (z[f"{split}_{i}"] if m["has_vec"] else None)}
                           for i, m in enumerate(meta[split])]
        return data
    data = {}
    for split in ("train", "dev"):
        print(f"Generating {split} clips...", flush=True)
        clips = make_clips(split)
        with tempfile.TemporaryDirectory(prefix="odf-vhead-") as td:
            data[split] = extract_clip_features(clips, td)
    meta, arrays = {}, {}
    for split, rows in data.items():
        meta[split] = []
        for i, r in enumerate(rows):
            meta[split].append({k: r[k] for k in ("family", "label", "identity",
                                                  "pooled", "coverage")})
            meta[split][-1]["has_vec"] = r["vec"] is not None
            if r["vec"] is not None:
                arrays[f"{split}_{i}"] = r["vec"]
    np.savez_compressed(cache, **arrays)
    meta_p.write_text(json.dumps(meta))
    return data


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def train_logreg(X, y, lam):
    mu, sd = X.mean(0), np.maximum(X.std(0), 1e-4)
    Xs = np.clip((X - mu) / sd, -6, 6)
    w = np.zeros(X.shape[1]); b = 0.0
    wts = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
    for _ in range(800):
        p = sigmoid(Xs @ w + b)
        g = Xs.T @ (wts * (p - y)) / len(y) + lam * w / len(y)
        gb = float((wts * (p - y)).mean())
        w -= 0.5 * g; b -= 0.5 * gb
    return w, b, mu, sd


def head_z(model, X):
    w, b, mu, sd = model
    return np.clip((X - mu) / sd, -6, 6) @ w + b


def fit_platt(xs, ys):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    wts = np.where(ys == 1, len(ys) / (2 * ys.sum()),
                   len(ys) / (2 * (len(ys) - ys.sum())))
    a, b = 1.0, 0.0
    for _ in range(2000):
        p = sigmoid(a * xs + b)
        a -= 0.5 * float((wts * (p - ys) * xs).mean())
        b -= 0.5 * float((wts * (p - ys)).mean())
    return float(a), float(b)


def family_auc(rows, scores):
    real = [s for r, s in zip(rows, scores) if r["label"] == 0]
    out = {}
    for fam in sorted({r["family"] for r in rows if r["label"] == 1}):
        fs = [s for r, s in zip(rows, scores) if r["family"] == fam]
        out[fam] = round(auc(fs + real, [1] * len(fs) + [0] * len(real)), 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    data = get_features(args.refresh)
    for split in ("train", "dev"):
        rows = [r for r in data[split] if r["vec"] is not None and r["pooled"] is not None]
        data[split] = rows
        from collections import Counter
        print(split, len(rows), Counter(r["family"] for r in rows))
    Xtr = np.stack([r["vec"] for r in data["train"]])
    ytr = np.array([r["label"] for r in data["train"]], float)
    Xdv = np.stack([r["vec"] for r in data["dev"]])
    ydv = np.array([r["label"] for r in data["dev"]], float)

    # Baseline: current shipped score = dev-Platt pooled face logit.
    cal = json.loads((ROOT / "checkpoints" / "video_calibration.json").read_text())
    def baseline(rows):
        return [float(sigmoid(cal["platt_a"] * math.log(
            min(max(r["pooled"], 1e-6), 1 - 1e-6) /
            (1 - min(max(r["pooled"], 1e-6), 1 - 1e-6))) + cal["platt_b"]))
            for r in rows]
    base_dev = baseline(data["dev"])
    base = {"dev_auc": round(auc(base_dev, list(ydv)), 4),
            "dev_eer": round(eer(base_dev, list(ydv)), 4),
            "dev_real_fp_at_0.5": f"{sum(s >= 0.5 for s, r in zip(base_dev, data['dev']) if r['label'] == 0)}/"
                                  f"{sum(r['label'] == 0 for r in data['dev'])}",
            "dev_family_auc": family_auc(data["dev"], base_dev)}
    print("baseline dev:", base)

    # Feature variants: full / boundary+tail only / face310+tail only.
    from opendeepfake.video_head import BOUNDARY_DIM, CLIP_DIM
    variants = {
        "full": list(range(CLIP_DIM)),
        "boundary_tail": list(range(310, CLIP_DIM)),
        "face310_tail": list(range(310)) + list(range(310 + 2 * BOUNDARY_DIM, CLIP_DIM)),
    }
    # Candidates: head variant x lambda x fusion weight with the pooled
    # still-face logit (standardised on train). The head alone trades
    # morph strength for blend/boundary strength; fusion keeps both.
    # Selection: max dev AUC among candidates whose dev morph/synthetic
    # family AUC drops vs baseline are within the pre-set guardrail.
    def _logit(p):
        p = min(max(p, 1e-6), 1 - 1e-6)
        return math.log(p / (1 - p))
    p_tr = np.array([_logit(r["pooled"]) for r in data["train"]])
    p_dv = np.array([_logit(r["pooled"]) for r in data["dev"]])
    trials = []
    for name, idx in variants.items():
        for lam in (1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
            model = train_logreg(Xtr[:, idx], ytr, lam)
            z_tr = head_z(model, Xtr[:, idx])
            z_dv = head_z(model, Xdv[:, idx])
            for w_head in (0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
                z = (w_head * (z_dv - z_tr.mean()) / z_tr.std()
                     + (1 - w_head) * (p_dv - p_tr.mean()) / p_tr.std())
                fam = family_auc(data["dev"], list(z))
                drops = [base["dev_family_auc"][f] - fam[f]
                         for f in ("morph_anim", "synthetic_anim")]
                trials.append({"variant": name, "lambda": lam, "w_head": w_head,
                               "dev_auc": round(auc(list(z), list(ydv)), 4),
                               "guardrail_ok": all(
                                   d <= ACCEPT["max_family_auc_drop"] for d in drops),
                               "model": model, "idx": idx, "z_dev": z,
                               "fusion": {"w_head": w_head,
                                          "head_mu": round(float(z_tr.mean()), 6),
                                          "head_sd": round(float(z_tr.std()), 6),
                                          "pooled_mu": round(float(p_tr.mean()), 6),
                                          "pooled_sd": round(float(p_tr.std()), 6)}})
    ok = [t for t in trials if t["guardrail_ok"]]
    best = max(ok or trials, key=lambda t: t["dev_auc"])
    print("best candidate:", best["variant"], best["lambda"],
          "w_head", best["w_head"], "dev AUC", best["dev_auc"])
    z_dev = best["z_dev"]
    a, b = fit_platt(z_dev, ydv)
    # Operating-point offset: dev-selected (max dev balanced accuracy
    # over a small grid) so calibration does not buy AUC with extra
    # real-face false positives at the shipped 0.5 point.
    best_off, best_bal = 0.0, -1.0
    for off in np.arange(-1.2, 0.001, 0.05):
        s = sigmoid(a * z_dev + b + off)
        bal = 0.5 * (float(((s >= 0.5) & (ydv == 1)).mean() / max(ydv.mean(), 1e-9))
                     + float(((s < 0.5) & (ydv == 0)).mean()
                             / max(1 - ydv.mean(), 1e-9)))
        if bal > best_bal:
            best_bal, best_off = bal, float(off)
    b = b + best_off
    print(f"dev calibration offset {best_off:.2f} (dev balanced acc {best_bal:.4f})")
    head_dev = list(sigmoid(a * z_dev + b))
    head = {"variant": best["variant"], "lambda": best["lambda"],
            "w_head": best["w_head"], "fusion": best["fusion"],
            "dev_auc": round(auc(head_dev, list(ydv)), 4),
            "dev_eer": round(eer(head_dev, list(ydv)), 4),
            "dev_real_fp_at_0.5": f"{sum(s >= 0.5 for s, r in zip(head_dev, data['dev']) if r['label'] == 0)}/"
                                  f"{sum(r['label'] == 0 for r in data['dev'])}",
            "dev_family_auc": family_auc(data["dev"], head_dev),
            "platt": {"a": round(a, 6), "b": round(b, 6)},
            "calibration_offset_dev": round(best_off, 4),
            "dev_balanced_acc_at_0.5": round(best_bal, 4)}
    print("best head dev:", head)

    fp_base = int(base["dev_real_fp_at_0.5"].split("/")[0])
    fp_head = int(head["dev_real_fp_at_0.5"].split("/")[0])
    fam_drops = {f: round(base["dev_family_auc"][f] - head["dev_family_auc"][f], 4)
                 for f in ("morph_anim", "synthetic_anim")}
    accepted = (head["dev_auc"] >= base["dev_auc"] + ACCEPT["min_dev_auc_gain"]
                and fp_head <= fp_base + ACCEPT["max_real_fp_increase"]
                and all(d <= ACCEPT["max_family_auc_drop"] for d in fam_drops.values()))
    report = {
        "method": "video head: logistic over clip-mean 310-d face vector + "
                  "blending-boundary features + temporal spread; trained on "
                  "self-generated manipulations from TRAIN identities, "
                  "selected/calibrated on DEV identities",
        "is_not": "Not Celeb-DF/FaceForensics++ proof; generated simulation. "
                  "Bundled held-out benchmark and swap pairs are measurement only.",
        "acceptance_rule_preset": ACCEPT,
        "train_n": len(data["train"]), "dev_n": len(data["dev"]),
        "baseline_current": base, "head": head,
        "family_auc_drops": fam_drops, "accepted": bool(accepted),
        "trials": [{k: t[k] for k in ("variant", "lambda", "w_head", "dev_auc",
                                      "guardrail_ok")} for t in trials],
        "runtime_s": round(time.time() - t0, 1),
    }
    if accepted:
        w_full = np.zeros(CLIP_DIM); mu_full = np.zeros(CLIP_DIM); sd_full = np.ones(CLIP_DIM)
        w, bias, mu, sd = best["model"]
        w_full[best["idx"]] = w; mu_full[best["idx"]] = mu; sd_full[best["idx"]] = sd
        ck = {"model": "video-head-1.1.0", "clip_dim": CLIP_DIM,
              "variant": best["variant"], "lambda": best["lambda"],
              "w": [round(float(v), 6) for v in w_full], "b": round(float(bias), 6),
              "mu": [round(float(v), 6) for v in mu_full],
              "sd": [round(float(v), 6) for v in sd_full],
              "platt": head["platt"], "fusion": best["fusion"],
              "training": "self-generated blend/splice/self-blend/inner-edit/"
                          "morph/synthetic from TRAIN identities; DEV selection",
              "dev_auc": head["dev_auc"], "baseline_dev_auc": base["dev_auc"],
              "limits": "Simulation-trained; not licensed face-swap video proof."}
        (ROOT / "checkpoints" / "video_head.json").write_text(json.dumps(ck, indent=2))
        print("ACCEPTED: wrote checkpoints/video_head.json")
    else:
        print("REJECTED by pre-set rule: checkpoint not written")
    (ROOT / "benchmarks" / "video_head_results.json").write_text(
        json.dumps(report, indent=2))
    print(json.dumps(report, indent=2)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
