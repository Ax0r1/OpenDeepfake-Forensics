#!/usr/bin/env python3
"""Protocol-balanced still-face operating threshold (2027-01-01).

The shipped threshold was the dev EER point over morph+synthetic
protocol rows only, which left the own-local-manipulation protocol
at dev balanced accuracy 0.742 while morph/synthetic sat at
0.955/0.978. This script selects the threshold on the dev split
only, maximising mean balanced accuracy over the morph, synthetic,
own-local and img256 dev protocols (cached gate-passing features in
``data/face_open/.face_cache.npz``, scored through the shipped
checkpoint), and writes it into the checkpoint. AUC/EER are
unchanged (threshold only); eval is never read here. Selection
evidence: ``benchmarks/strengthening_2027_01_01.json``.
Version stays 1.1.0.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def gate(m):
    if m["fallback"]:
        return False
    af = ((m["box"][2] - m["box"][0]) * (m["box"][3] - m["box"][1])
          / max(m["img_w"] * m["img_h"], 1))
    return (0.01 <= af <= 1.0
            and (m["box"][2] - m["box"][0]) >= 0.12 * m["img_w"]
            and (m["eye_verified"] or m["loc_conf"] >= 0.50)
            and not (m["skin_frac"] > 0.97 and not m["eye_verified"])
            and not (af > 0.98 and not m["eye_verified"]))


def main():
    import numpy as np
    from opendeepfake.face_forensics import _decode_b64_f16

    data = ROOT / "data" / "face_open"
    X = np.load(data / ".face_cache.npz")["X"].astype(float)
    meta = json.loads((data / ".face_cache_meta.json").read_text())
    ck_path = ROOT / "checkpoints" / "face_open_ensemble.json"
    ck = json.loads(ck_path.read_text())
    if ck.get("threshold_selection"):
        raise SystemExit("threshold already strengthened; refusing to refit")

    idx = np.array(ck["feature_indices"])
    Z = np.clip((X[:, idx] - np.array(ck["mu"])) / np.array(ck["sd"]), -6, 6)

    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -35, 35)))

    def logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    mem = []
    for m in ck["members"]:
        W1 = _decode_b64_f16(m["W1_b64_f16"], m["W1_shape"])
        W2 = _decode_b64_f16(m["W2_b64_f16"], m["W2_shape"])
        mem.append(sigmoid(np.maximum(0, Z @ W1 + np.array(m["b1"]))
                           @ W2.ravel() + m["b2"][0]))
    mlp = np.mean(mem, axis=0)
    lr_z = Z @ np.array(ck["logreg"]["w"]) + ck["logreg"]["b"]
    fus = ck["fusion"]
    fused_z = (fus["weights"]["face_mlp"]
               * (logit(mlp) - fus["logit_mu"]["face_mlp"])
               / fus["logit_sd"]["face_mlp"]
               + fus["weights"]["face_logreg"]
               * (lr_z - fus["logit_mu"]["face_logreg"])
               / fus["logit_sd"]["face_logreg"])
    score = sigmoid(ck["platt"]["a"] * fused_z + ck["platt"]["b"])
    cal = ck["small_face_calibration"]
    for i, m in enumerate(meta):
        if (max(m["img_w"], m["img_h"]) <= cal["max_image_side"]
                and (m["box"][2] - m["box"][0]) <= cal["max_box_width"]):
            score[i] = sigmoid(logit(score[i]) + cal["logit_offset"])

    rows = [i for i, m in enumerate(meta)
            if gate(m) and m["split"] == "dev"]

    def sub(pred):
        return np.array([i for i in rows if pred(meta[i])], dtype=int)

    protocols = {
        "morph": sub(lambda m: m["kind"] == "base" and (
            m["stratum"] == "frll_real" or m["stratum"].startswith("morph_"))),
        "synthetic": sub(lambda m: m["kind"] == "base" and (
            m["stratum"] == "synvis_fake"
            or m["stratum"] in ("fairface_real", "ffhq_real"))),
        "local": sub(lambda m: m["kind"] == "own" or (
            m["kind"] == "base" and m["label"] == 0)),
        "img256": sub(lambda m: m["kind"] == "img256"),
    }

    def bal(ii, thr):
        y = np.array([meta[i]["label"] for i in ii])
        p = (score[ii] >= thr).astype(int)
        return 0.5 * ((p[y == 1] == 1).mean() + (p[y == 0] == 0).mean())

    old_thr = ck["dev_threshold"]
    best = None
    for thr in np.linspace(0.05, 0.95, 181):
        val = float(np.mean([bal(v, thr) for v in protocols.values()]))
        if best is None or val > best[1]:
            best = (float(thr), val)
    thr, val = best
    print(f"dev mean balanced accuracy {val:.4f} at threshold {thr:.3f} "
          f"(was {np.mean([bal(v, old_thr) for v in protocols.values()]):.4f} "
          f"at {old_thr})")
    for name, ii in protocols.items():
        print(f"  dev {name}: {bal(ii, old_thr):.4f} -> {bal(ii, thr):.4f}")
    ck["dev_threshold"] = round(thr, 4)
    ck["threshold_selection"] = {
        "method": "dev only: maximise mean balanced accuracy over morph/"
                  "synthetic/own-local/img256 dev protocols (181-point "
                  "grid 0.05-0.95); replaces morph+synthetic dev EER "
                  "point; AUC/EER unchanged",
        "previous_threshold": old_thr,
        "dev_mean_balanced_accuracy": round(val, 4),
        "script": "scripts/face_threshold_strengthen.py",
        "evidence": "benchmarks/strengthening_2027_01_01.json",
    }
    ck_path.write_text(json.dumps(ck))
    print(f"wrote {ck_path}")


if __name__ == "__main__":
    main()
