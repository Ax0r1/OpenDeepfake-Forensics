#!/usr/bin/env python3
"""Fuse the LFCC/extra ensemble score with the GPU RawNetLite score.

One short command for the laptop that holds both checkpoints
(target: under ~15 minutes; it scores only the seed-42 dev/eval
subsamples, 600 + 994 files, never the full 71k eval):

    python scripts/ensemble_audio.py --data data\\asvspoof2019\\LA

Protocol (no leakage):
- Dev subset: 300 bonafide + 300 spoof, seed 42 (same subsample as
  scripts/train_audio_lfcc.py). Eval subset: 500 + 500, seed 42,
  unseen attacks A07-A19 -- identical to the published benchmark.
- The convex fusion weight w in
  logit = w * logit(lfcc_score) + (1 - w) * logit(gpu_score)
  and the operating threshold are selected on DEV ONLY.
- Eval is scored once, after w and the threshold are frozen, and
  reported overall and per attack for LFCC alone, GPU alone and the
  fused score. Scores are evidence indicators, not proof.

If the GPU checkpoint is missing the script stops with a clear
error and writes nothing; no number is ever fabricated.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_audio_gpu import (  # noqa: E402
    build_manifests, eer_with_threshold, roc_auc, summarise,
)

VERSION = "1.1.0"


def subsample(rows, n_bon, n_spoof, seed=42):
    """Same deterministic subsample as scripts/benchmark_asvspoof.py."""
    rng = random.Random(seed)
    bon = [r for r in rows if r["label"] == 0]
    spoof_by = defaultdict(list)
    for r in rows:
        if r["label"] == 1:
            spoof_by[r["attack_id"]].append(r)
    rng.shuffle(bon)
    chosen = bon[:n_bon]
    attacks = sorted(spoof_by)
    per = max(1, n_spoof // max(len(attacks), 1))
    spoof = []
    for attack in attacks:
        lst = spoof_by[attack][:]
        rng.shuffle(lst)
        spoof += lst[:per]
    rng.shuffle(spoof)
    chosen += spoof[:n_spoof]
    rng.shuffle(chosen)
    return chosen


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))


def fuse(lfcc_scores, gpu_scores, weight):
    return [sigmoid(weight * logit(a) + (1 - weight) * logit(b))
            for a, b in zip(lfcc_scores, gpu_scores)]


def select_weight(lfcc_scores, gpu_scores, labels):
    """Grid-search the convex fusion weight on dev AUC only."""
    scored = []
    for step in range(21):
        w = step / 20.0
        auc = roc_auc(fuse(lfcc_scores, gpu_scores, w), labels)
        if auc is not None:
            scored.append((auc, w))
    best_auc = max(a for a, _ in scored)
    # Tie-break toward equal weights: dev is small and seen-attack,
    # so an extreme weight needs a clear dev margin to win.
    best_w = min((w for a, w in scored if a >= best_auc - 1e-9),
                 key=lambda w: abs(w - 0.5))
    return best_w, best_auc


def per_attack(scores, rows):
    out = {}
    for attack in sorted({r["attack_id"] for r in rows if r["label"] == 1}):
        idx = [i for i, r in enumerate(rows)
               if r["label"] == 0 or r["attack_id"] == attack]
        sub_s = [scores[i] for i in idx]
        sub_y = [rows[i]["label"] for i in idx]
        out[attack] = {
            "spoof_samples": sum(sub_y),
            "roc_auc": roc_auc(sub_s, sub_y),
            "eer": eer_with_threshold(sub_s, sub_y)["eer"],
        }
    return out


def _lfcc_one(path):
    """Top-level worker (picklable for Windows multiprocessing)."""
    from opendeepfake.audio_lfcc import (
        extra_pooled, lfcc_pooled, load_checkpoint, predict,
    )
    from opendeepfake.detectors.audio import decode_wav, features

    ck = load_checkpoint()
    x, sr = decode_wav(path)
    pred = predict(
        ck, lfcc_pooled(x, sr), features(path),
        extra=extra_pooled(x, sr) if ck.get("extra") else None)
    return pred["score"]


def lfcc_scores(rows, workers=4):
    """Published LFCC/extra ensemble score per row (CPU, exact)."""
    from opendeepfake.audio_lfcc import load_checkpoint

    if load_checkpoint() is None:
        raise SystemExit(
            "ERROR: checkpoints/audio_lfcc_mlp_asvspoof2019.json not "
            "found; cannot compute the LFCC ensemble score.")
    paths = [r["path"] for r in rows]
    if workers and workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_lfcc_one, paths, chunksize=16))
    return [_lfcc_one(p) for p in paths]


def gpu_scores(rows, checkpoint, batch_size, num_workers):
    """GPU RawNetLite P(spoof) per row from the laptop checkpoint."""
    ck_path = Path(checkpoint)
    if not ck_path.is_file():
        raise SystemExit(
            f"ERROR: GPU checkpoint {ck_path} not found. Train it "
            "first (python scripts/train_audio_gpu.py --quick to "
            "check generalisation in minutes); no ensemble number "
            "is fabricated without it.")
    import torch

    from train_audio_gpu import RawNetLite, score_rows

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RawNetLite().to(device)
    state = torch.load(ck_path, map_location=device)
    model.load_state_dict(state["model_state"])
    scores, _ = score_rows(model, rows, device, batch_size,
                           num_workers, device.type == "cuda")
    return scores


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Fuse LFCC ensemble + GPU RawNetLite scores; "
                    "weight and threshold from dev only.")
    parser.add_argument("--data", default="data/asvspoof2019/LA")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--gpu-checkpoint",
                        default="checkpoints/audio_gpu.pt")
    parser.add_argument("--results",
                        default="benchmarks/audio_ensemble_results.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4,
                        help="CPU processes for LFCC feature scoring "
                             "(default: %(default)s)")
    args = parser.parse_args(argv)
    started = time.time()

    manifests = build_manifests(args.data, args.manifest_dir)
    dev_rows = subsample(manifests["dev"], 300, 300)
    eval_rows = subsample(manifests["eval"], 500, 500)
    print(f"dev subset {len(dev_rows)}, eval subset {len(eval_rows)} "
          "(seed 42, same as published benchmark)", flush=True)

    print("scoring dev with LFCC ensemble...", flush=True)
    dev_lfcc = lfcc_scores(dev_rows, args.workers)
    print("scoring dev with GPU model...", flush=True)
    dev_gpu = gpu_scores(dev_rows, args.gpu_checkpoint,
                         args.batch_size, args.num_workers)
    dev_y = [r["label"] for r in dev_rows]
    weight, dev_fused_auc = select_weight(dev_lfcc, dev_gpu, dev_y)
    dev_fused = fuse(dev_lfcc, dev_gpu, weight)
    threshold = eer_with_threshold(dev_fused, dev_y)["threshold"]
    print(f"fusion weight (dev only): LFCC {weight:.2f} / "
          f"GPU {1 - weight:.2f}; dev fused AUC {dev_fused_auc:.4f}; "
          f"threshold {threshold:.4f}", flush=True)

    print("scoring eval subset (unseen attacks A07-A19)...", flush=True)
    eval_lfcc = lfcc_scores(eval_rows, args.workers)
    eval_gpu = gpu_scores(eval_rows, args.gpu_checkpoint,
                          args.batch_size, args.num_workers)
    eval_y = [r["label"] for r in eval_rows]
    eval_fused = fuse(eval_lfcc, eval_gpu, weight)

    result = {
        "status": "completed",
        "version": VERSION,
        "dataset": "ASVspoof 2019 LA (ODC-By 1.0, Edinburgh DataShare)",
        "protocol": "seed-42 dev (300+300) / eval (500+500) subsamples, "
                    "identical to the published LFCC benchmark; fusion "
                    "weight and threshold selected on dev only; eval "
                    "scored once with both frozen; unseen attacks "
                    "A07-A19; scores are evidence, not proof",
        "fusion_weight_lfcc": weight,
        "fusion_weight_gpu": 1 - weight,
        "threshold_from_dev": threshold,
        "dev": {
            "lfcc": summarise(dev_lfcc, dev_y),
            "gpu": summarise(dev_gpu, dev_y),
            "fused": summarise(dev_fused, dev_y, threshold),
        },
        "eval": {
            "lfcc": summarise(eval_lfcc, eval_y, threshold),
            "gpu": summarise(eval_gpu, eval_y, threshold),
            "fused": summarise(eval_fused, eval_y, threshold),
            "fused_per_attack": per_attack(eval_fused, eval_rows),
            "lfcc_per_attack": per_attack(eval_lfcc, eval_rows),
            "gpu_per_attack": per_attack(eval_gpu, eval_rows),
        },
        "elapsed_s": round(time.time() - started, 1),
    }
    out = Path(args.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name in ("lfcc", "gpu", "fused"):
        m = result["eval"][name]
        print(f"eval {name:5s}: AUC {m['roc_auc']:.4f}  "
              f"EER {m['eer']:.4f}  balanced accuracy "
              f"{m['balanced_accuracy']:.4f}")
    print(f"results: {out}  ({result['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
