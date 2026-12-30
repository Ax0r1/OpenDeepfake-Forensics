#!/usr/bin/env python3
"""Recalibrate the shipped face checkpoint without retraining.

Why: on the bundled 256 px sample, downscaled real studio portraits
crossed the dev threshold (frll_real acc 0.4286). Diagnosis on the
cached features (data/face_open, gitignored): the equal-weight
MLP/logreg logit fusion let the logreg component (256 px AUC 0.65
on the sample split) drag down the MLP ensemble, and small faces
in small images carry a systematic positive logit shift (paired
dev FRLL img256-vs-base shift +1.93).

Fix, selected on DEV only (eval/sample reported, never tuned on):
- fusion weights face_mlp 0.8 / face_logreg 0.2 (dev composite of
  morph/synthetic/local/img256 AUC + img256 balanced accuracy);
- protocol-balanced Platt + EER threshold recomputed on dev
  (base+aug2+img256), as in scripts/train_face_open.py;
- small-face calibration: logit offset -1.0 when the image side is
  <=320 px and the localised box width is <=120 px (dev grid over
  box width x offset; framing-dependent, disclosed in the docs).

Members, features and training data are unchanged. Writes
checkpoints/face_open_ensemble.json and
benchmarks/face_open_results.json from the feature cache; fails
honestly if the cache is absent. See
docs/competition/FACE_EXPERIMENT_LOG.md for the experiment log,
including rejected retrain variants.
"""
from __future__ import annotations
import importlib.util, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data" / "face_open"
FUSION_WEIGHTS = {"face_mlp": 0.8, "face_logreg": 0.2}
SMALL_FACE = {"max_image_side": 320, "max_box_width": 120,
              "logit_offset": -1.0,
              "selection": "dev only: box-width x offset grid, "
                           "max dev img256 balanced accuracy s.t. "
                           "dev morph/synthetic/local AUC guardrails"}


def main():
    import numpy as np
    from opendeepfake.face_forensics import _decode_b64_f16, load_checkpoint
    spec = importlib.util.spec_from_file_location(
        "train_face_open", ROOT / "scripts" / "train_face_open.py")
    tf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tf)
    cache, meta_file = DATA / ".face_cache.npz", DATA / ".face_cache_meta.json"
    if not cache.is_file() or not meta_file.is_file():
        print("ERROR: feature cache missing; run scripts/train_face_open.py "
              "with data/face_open present first. Nothing written.")
        return 2
    ck = load_checkpoint()
    if ck is None:
        print("ERROR: face checkpoint missing. Nothing written.")
        return 2
    X = np.load(cache)["X"]
    meta = json.loads(meta_file.read_text())
    for m in meta:
        m["gate"] = tf.gate(m)
    idx = np.array(ck["feature_indices"])
    x = np.clip((X[:, idx] - np.array(ck["mu"])) / np.array(ck["sd"]), -6, 6)
    mem = []
    for m in ck["members"]:
        W1 = _decode_b64_f16(m["W1_b64_f16"], m["W1_shape"])
        W2 = _decode_b64_f16(m["W2_b64_f16"], m["W2_shape"])
        mem.append(tf.sigmoid(np.maximum(0, x @ W1 + np.array(m["b1"]))
                              @ W2.ravel() + m["b2"][0]))
    comp = {"face_mlp": tf.logit(np.mean(mem, axis=0)),
            "face_logreg": tf.logit(tf.sigmoid(
                x @ np.array(ck["logreg"]["w"]) + ck["logreg"]["b"]))}

    def where(pred):
        return np.array([i for i, m in enumerate(meta)
                         if m["gate"] and pred(m)])

    dev = where(lambda m: m["split"] == "dev"
                and m["kind"] in ("base", "aug2", "img256"))
    logit_mu = {k: float(v[dev].mean()) for k, v in comp.items()}
    logit_sd = {k: float(v[dev].std() or 1.0) for k, v in comp.items()}
    z = sum(FUSION_WEIGHTS[k] * (comp[k] - logit_mu[k]) / logit_sd[k]
            for k in comp)
    y_dev = np.array([meta[i]["label"] for i in dev])
    w_dev = np.zeros(len(dev))
    for pred in (lambda m: m["stratum"].startswith(("frll_real", "morph_")),
                 lambda m: m["stratum"].startswith(
                     ("synvis_fake", "fairface_real", "ffhq_real"))):
        sel = [j for j, i in enumerate(dev) if pred(meta[i])]
        for j in sel:
            w_dev[j] += 1.0 / max(len(sel), 1)
    pw, pb = tf.train_logreg(z[dev][:, None], y_dev, w_dev,
                             l2=0.01, epochs=300)
    platt = {"a": float(pw[0]), "b": float(pb)}
    s = tf.sigmoid(platt["a"] * z + platt["b"])
    # Small-face calibration (dev-selected; see module docstring).
    small = np.array([i for i, m in enumerate(meta) if m["gate"]
                      and max(m["img_w"], m["img_h"]) <= SMALL_FACE["max_image_side"]
                      and (m["box"][2] - m["box"][0]) <= SMALL_FACE["max_box_width"]])
    s[small] = tf.sigmoid(tf.logit(s[small]) + SMALL_FACE["logit_offset"])
    _, thr = tf.eer_threshold(y_dev, s[dev], w_dev)
    lo = float(np.quantile(s[dev][y_dev == 0], 0.90))
    hi = float(np.quantile(s[dev][y_dev == 1], 0.10))
    if lo > hi:
        lo, hi = hi, lo
    print(f"fusion={FUSION_WEIGHTS} platt={platt} threshold={thr:.4f} "
          f"band=[{lo:.4f},{hi:.4f}] small_face_rows={len(small)}")

    def protocol(split):
        def sub(pred):
            sel = where(lambda m: m["split"] == split and pred(m))
            if len(sel) == 0 or len({meta[i]["label"] for i in sel}) < 2:
                return None
            out = tf.metrics([meta[i]["label"] for i in sel], s[sel], thr)
            out["auc_bootstrap_ci95"] = tf.bootstrap_ci(
                [meta[i]["label"] for i in sel], s[sel])
            return out
        return {
            "morph_frll_vs_dim": sub(lambda m: m["kind"] == "base" and (
                m["stratum"] == "frll_real"
                or m["stratum"].startswith("morph_"))),
            "synthetic_fairface_ffhq_vs_synvis": sub(
                lambda m: m["kind"] == "base" and (
                    m["stratum"] == "synvis_fake"
                    or m["stratum"] in ("fairface_real", "ffhq_real"))),
            "own_local_manipulation": sub(lambda m: m["kind"] == "own" or (
                m["kind"] == "base" and m["label"] == 0)),
            "augmented_robustness": sub(
                lambda m: m["kind"] in ("aug", "aug2")),
            "img256_whole_image_diagnostic": sub(
                lambda m: m["kind"] == "img256"),
        }

    results = {
        "protocol": "identity-disjoint still-face; dev selection/calibration; "
                    "eval reported; per-protocol metrics (pooled is "
                    "domain-confounded). Recalibrated 2026-12-30: fusion "
                    "0.8/0.2 + small-face logit offset, dev-selected; "
                    "members unchanged. Cache/gate row counts drift "
                    "slightly from the original training run (disclosed).",
        "feature_dim_used": int(len(idx)),
        "fusion_weights": FUSION_WEIGHTS,
        "small_face_calibration": SMALL_FACE,
        "dev_threshold": round(float(thr), 4),
        "platt": platt,
    }
    for split in ("dev", "eval", "sample"):
        results[split] = protocol(split)
        per = {}
        base_all = [m for m in meta
                    if m["split"] == split and m["kind"] == "base"]
        score_by_path = {meta[i]["path"]: float(s[i]) for i in
                         where(lambda m: m["split"] == split
                               and m["kind"] == "base")}
        for st in sorted({m["stratum"] for m in base_all}):
            sel = [m for m in base_all if m["stratum"] == st]
            ok = [m for m in sel if m["gate"]]
            per[st] = {
                "n": len(sel), "scored": len(ok),
                "coverage": round(len(ok) / max(len(sel), 1), 4),
                "mean_score": (round(float(np.mean(
                    [score_by_path[m["path"]] for m in ok])), 4) if ok else None),
                "acc_at_dev_threshold": (round(float(np.mean([
                    (score_by_path[m["path"]] >= thr) == bool(m["label"])
                    for m in ok])), 4) if ok else None)}
        results[split + "_per_stratum"] = per
        print(split, json.dumps(results[split]))
    ev = where(lambda m: m["split"] == "eval" and m["kind"] == "base")
    y_ev = np.array([meta[i]["label"] for i in ev])
    decided = (s[ev] < lo) | (s[ev] > hi)
    results["inconclusive_band_from_dev"] = {
        "band": [round(lo, 4), round(hi, 4)],
        "eval_inconclusive_frac": round(float(1 - decided.mean()), 4),
        "eval_decided_error": round(float(np.mean(
            (s[ev][decided] >= thr).astype(int) != y_ev[decided])), 4),
        "eval_error_no_rejection": round(float(np.mean(
            (s[ev] >= thr).astype(int) != y_ev)), 4)}
    print("inconclusive", results["inconclusive_band_from_dev"])

    ck["fusion"] = {"weights": FUSION_WEIGHTS, "bias": 0.0,
                    "logit_mu": logit_mu, "logit_sd": logit_sd}
    ck["platt"] = platt
    ck["dev_threshold"] = round(float(thr), 4)
    ck["inconclusive_band"] = [round(lo, 4), round(hi, 4)]
    ck["small_face_calibration"] = SMALL_FACE
    ck["eval_metrics"] = results["eval"]
    ck["dev_metrics"] = results["dev"]
    ck["limitations"] = (
        "Still-face morph/synthetic/local-manipulation evidence only; "
        "NOT benchmarked on FaceForensics++/Celeb-DF face-swap video; "
        "frontal-face localisation gate (coverage per stratum in "
        "benchmarks/face_open_results.json); pooled metrics are "
        "domain-confounded; small-face calibration is framing-dependent "
        "(image <=320 px and box width <=120 px); score is evidence, "
        "never proof.")
    (ROOT / "checkpoints" / "face_open_ensemble.json").write_text(json.dumps(ck))
    (ROOT / "benchmarks" / "face_open_results.json").write_text(
        json.dumps(results, indent=2))
    print("wrote checkpoint + benchmarks/face_open_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
