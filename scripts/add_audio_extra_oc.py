#!/usr/bin/env python3
"""Add the extra-front-end one-class member to the audio checkpoint.

Strengthening step 2027-01-01. Candidate selection (36 one-class
candidates, train leave-one-attack-out + dev only, eval as guard) is
recorded in ``benchmarks/strengthening_2027_01_01.json``; this script
only performs the kept integration:

- fit ``extra_oc`` (bona-fide-only scaler + PCA-32 + diagonal GMM
  k=4) on bona-fide rows of the enlarged ASVspoof 2019 LA train
  cache (``train_big_extra.npz`` in ``--work``; labels from
  ``protocols.json`` in the same directory -- dataset audio/features
  are not redistributed, see scripts/train_audio_lfcc.py);
- fusion weights: shipped components scaled by 0.90, ``extra_oc_gmm``
  weight 0.10, standardised by its LOAO out-of-fold mean/sd
  (``--loao-mu`` / ``--loao-sd``, from the selection experiment;
  the score includes the Gaussian 2*pi constant, matching phys_oc);
- Platt calibration and EER threshold refit on the dev partition
  only (``dev_lfcc.npz`` / ``dev_extra.npz`` / ``dev_phys.npz``).

Version stays 1.1.0. Refuses to run twice on the same checkpoint.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True,
                    help="dir with protocols.json + *_lfcc/_extra caches")
    ap.add_argument("--phys-work", required=True,
                    help="dir with dev_phys.npz")
    ap.add_argument("--checkpoint",
                    default=str(ROOT / "checkpoints"
                                / "audio_lfcc_mlp_asvspoof2019.json"))
    ap.add_argument("--loao-mu", type=float, required=True)
    ap.add_argument("--loao-sd", type=float, required=True)
    ap.add_argument("--weight", type=float, default=0.10)
    args = ap.parse_args()

    import numpy as np
    from opendeepfake.audio_extra_oc import (EXTRA_OC_WEIGHT, extra_oc_score,
                                            fit_extra_oc)
    from opendeepfake.audio_lfcc import load_checkpoint, predict
    from opendeepfake.evaluation import eer_with_threshold, metrics
    from train_audio_lfcc import platt_fit

    if abs(args.weight - EXTRA_OC_WEIGHT) > 1e-12:
        raise SystemExit("weight is frozen at the LOAO-selected 0.10")
    work = Path(args.work)
    proto = json.loads((work / "protocols.json").read_text())
    meta = {r["id"]: r for rows in proto.values() for r in rows}

    ck_path = Path(args.checkpoint)
    ck = json.loads(ck_path.read_text())
    if ck.get("extra_oc"):
        raise SystemExit("checkpoint already has extra_oc; refusing to refit")

    z = np.load(work / "train_big_extra.npz", allow_pickle=True)
    ids = list(z["ids"])
    y = np.array([meta[i]["label"] for i in ids])
    extra_oc = fit_extra_oc(z["extra"][y == 0].astype(float))
    print(f"fitted extra_oc on {int((y == 0).sum())} bona-fide train rows")

    # Dev fused logit under the new fusion, for Platt/threshold only.
    dev_l = np.load(work / "dev_lfcc.npz", allow_pickle=True)
    dev_e = np.load(work / "dev_extra.npz", allow_pickle=True)
    dev_p = np.load(Path(args.phys_work) / "dev_phys.npz", allow_pickle=True)
    pmap = {i: x for i, x in zip(dev_p["ids"], dev_p["X"])}
    dev_ids = list(dev_l["ids"])
    assert dev_ids == list(dev_e["ids"])
    y_dev = [meta[i]["label"] for i in dev_ids]
    old_ck = load_checkpoint(str(ck_path))
    z_dev = []
    for i, fid in enumerate(dev_ids):
        r = predict(old_ck, dev_l["X"][i], extra=dev_e["extra"][i],
                    phys=pmap[fid])
        cand = extra_oc_score(extra_oc, dev_e["extra"][i].astype(float))
        z_dev.append((1 - args.weight) * r["fused_logit"]
                     + args.weight * (cand - args.loao_mu) / args.loao_sd)
    z_dev = np.array(z_dev)
    a, b = platt_fit(z_dev, np.array(y_dev))
    p_dev = 1 / (1 + np.exp(-np.clip(a * z_dev + b, -35, 35)))
    thr = eer_with_threshold(p_dev.tolist(), y_dev)["threshold"]
    dev_metrics = metrics(p_dev.tolist(), y_dev, threshold=thr)
    print("dev", json.dumps({k: dev_metrics[k] for k in
                             ("roc_auc", "eer", "accuracy")}),
          "platt", a, b, "threshold", thr)

    fus = ck["fusion"]
    fus["weights"] = {k: round(v * (1 - args.weight), 6)
                      for k, v in fus["weights"].items()}
    fus["weights"]["extra_oc_gmm"] = args.weight
    fus["logit_mu"]["extra_oc_gmm"] = args.loao_mu
    fus["logit_sd"]["extra_oc_gmm"] = args.loao_sd
    fus["method"] = (
        "equal standardised weights 0.225 over lfcc_mlp+extra_mlp+"
        "phys_mlp+phys_oc_gmm plus extra_oc_gmm (one-class bona-fide "
        "PCA32+diag-GMM4 on the 439-d extra vector) at weight 0.10, "
        "standardised by LOAO OOF mean/sd; extra_logreg and DSP "
        "excluded with weight 0. Component and weight selected by "
        "train leave-one-attack-out + dev only (LOAO fused AUC "
        "0.9195->0.9241, EER 0.1613->0.1549 at weight 0.10; see "
        "benchmarks/strengthening_2027_01_01.json); Platt + threshold "
        "refit on dev only")
    ck["extra_oc"] = extra_oc
    ck["platt"] = {"a": a, "b": b}
    ck["dev_threshold"] = thr
    ck["model"] = "lfcc+extra+phys-mlp+phys-oc+extra-oc-gmm-ensemble-asvspoof2019-la"
    ck.setdefault("training", {})["extra_oc"] = (
        "bona-fide-only PCA32+diag-GMM4 on extra vector, weight 0.10, "
        "selected 2027-01-01 by LOAO+dev (36 candidates); "
        "scripts/add_audio_extra_oc.py")
    ck_path.write_text(json.dumps(ck))
    print(f"wrote {ck_path} ({ck_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
