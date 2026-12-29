#!/usr/bin/env python3
"""Train the LFCC-MLP audio model on ASVspoof 2019 LA (ODC-By 1.0).

Protocol (same eval subset as scripts/benchmark_asvspoof.py):
- Official train/dev/eval partitions; eval attacks A07-A19 unseen in
  training. Dev/eval are the deterministic seed-42 subsamples
  (dev 300+300, eval 500+500 requested) used for the DSP benchmark.
- Training uses an enlarged train-partition set: all 2,580 bonafide
  plus 1,500 spoof per known attack A01-A06 (seed 42), disclosed in
  the results file. No dev/eval audio is trained on.
- Model: 224-d pooled LFCC (opendeepfake.audio_lfcc) -> ensemble of
  8 MLPs (128 hidden, dropout 0.3, Adam, class-balanced batches,
  early stopping on dev AUC), logit-fused with the shipped 9-feature
  DSP logistic regression at the leave-one-attack-out stacking weight
  (w_dsp/w_mlp = 0.27, measured on the train partition), Platt
  calibration and EER threshold from dev only. Eval scored once.
- Only the selected subset is fetched from the official archive via
  HTTP range requests; no dataset audio is redistributed.

Usage:
  python scripts/train_audio_lfcc.py \
    --url "https://datashare.ed.ac.uk/server/api/core/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/content" \
    --work data/asvspoof_bench
"""
import argparse, base64, hashlib, json, math, random, sys, time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_asvspoof import RemoteZip, read_protocol, subsample, extract, FEATURES  # noqa: E402
from opendeepfake.audio_lfcc import lfcc_pooled, FEATURE_DIM  # noqa: E402
from opendeepfake.detectors.audio import decode_wav, features as dsp_features  # noqa: E402
from opendeepfake.evaluation import metrics, eer_with_threshold, group_bootstrap_ci  # noqa: E402

FUSION_W_DSP = 0.27  # leave-one-attack-out stacking ratio on train partition


def _pool_file(path):
    try:
        x, sr = decode_wav(path)
        return lfcc_pooled(x, sr)
    except Exception:  # noqa: BLE001 - undecodable files are dropped+counted
        return None


def lfcc_matrix(rows, split_dir, cache_path):
    import numpy as np
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        cached_ids = list(z["ids"])
        by_id = {r["id"]: r for r in rows}
        if cached_ids and all(i in by_id for i in cached_ids):
            return z["X"], [by_id[i] for i in cached_ids]
    from concurrent.futures import ProcessPoolExecutor
    paths = [str(split_dir / f"{r['id']}.flac") for r in rows]
    with ProcessPoolExecutor(max_workers=4) as ex:
        feats = list(ex.map(_pool_file, paths, chunksize=32))
    keep = [i for i, f in enumerate(feats) if f is not None]
    rows = [rows[i] for i in keep]
    X = np.stack([feats[i] for i in keep])
    np.savez(cache_path, X=X, ids=np.array([r["id"] for r in rows]))
    return X, rows


def dsp_z(rows, split_dir, ck, cache_path):
    import numpy as np
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    xs = []
    for r in rows:
        if r["id"] not in cache:
            f = dsp_features(str(split_dir / f"{r['id']}.flac"))
            cache[r["id"]] = {"x": [float(f[k]) for k in FEATURES]}
        xs.append(cache[r["id"]]["x"])
    cache_path.write_text(json.dumps(cache))
    X = np.array(xs)
    Xn = np.clip((X - np.array(ck["mu"])) / np.array(ck["sd"]), -6, 6)
    return Xn @ np.array(ck["w"]) + ck["b"]


def train_member(X, y, Xv, yv, seed, hidden=128, epochs=40, lr=1e-3,
                 wd=1e-4, drop=0.3, steps=100):
    import numpy as np
    rng = np.random.default_rng(seed)
    D = X.shape[1]
    W1 = rng.normal(0, math.sqrt(2 / D), (D, hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, math.sqrt(2 / hidden), (hidden, 1)); b2 = np.zeros(1)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    best, t = (-1.0, None), 0
    for ep in range(epochs):
        cur = lr * 0.5 * (1 + math.cos(math.pi * ep / epochs))
        for _ in range(steps):
            idx = np.concatenate([rng.choice(neg, 32), rng.choice(pos, 32)])
            xb, yb = X[idx], y[idx].astype(float)[:, None]
            pre = xb @ W1 + b1
            mask = (rng.random((len(idx), hidden)) > drop) / (1 - drop)
            h = np.maximum(0, pre) * mask
            p = 1 / (1 + np.exp(-(h @ W2 + b2)))
            gz = (p - yb) / len(idx)
            gh = (gz @ W2.T) * mask * (pre > 0)
            grads = [xb.T @ gh + wd * W1, gh.sum(0), h.T @ gz + wd * W2, gz.sum(0)]
            t += 1
            for j in range(4):
                m[j] = 0.9 * m[j] + 0.1 * grads[j]
                v[j] = 0.999 * v[j] + 0.001 * grads[j] ** 2
                params[j] -= cur * (m[j] / (1 - 0.9 ** t)) / (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
            W1, b1, W2, b2 = params
        if ep % 4 == 3 or ep == epochs - 1:
            auc = metrics(predict_member(params, Xv).tolist(), yv.tolist())["roc_auc"]
            if auc > best[0]:
                best = (auc, [p.copy() for p in params])
    return best


def predict_member(params, X):
    import numpy as np
    W1, b1, W2, b2 = params
    z = (np.maximum(0, X @ W1 + b1) @ W2 + b2).ravel()
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def logit(p):
    import numpy as np
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt_fit(z, y):
    import numpy as np
    z, y = np.array(z, float), np.array(y, float)
    a, b = 1.0, 0.0
    for _ in range(300):
        p = 1 / (1 + np.exp(-(a * z + b)))
        g = p - y
        a -= 0.05 * float((g * z).mean()); b -= 0.05 * float(g.mean())
    return float(a), float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--url-size", type=int, default=7640952520)
    ap.add_argument("--work", default="data/asvspoof_bench")
    ap.add_argument("--per-attack", type=int, default=1500)
    ap.add_argument("--seeds", type=int, default=8)
    args = ap.parse_args()
    import numpy as np
    t0 = time.time()
    work = Path(args.work)
    sizes = {"dev": (300, 300), "eval": (500, 500)}
    rows_by = {}
    with RemoteZip(args.url, args.url_size) as zf:
        train_rows = read_protocol(zf, "train")
        bon = [r for r in train_rows if r["label"] == 0]
        by = defaultdict(list)
        for r in train_rows:
            if r["label"] == 1:
                by[r["attack"]].append(r)
        rng = random.Random(42)
        big = list(bon)
        for a in sorted(by):
            lst = by[a][:]; rng.shuffle(lst); big += lst[:args.per_attack]
        rows_by["train_big"] = big
        for split, (nb, ns) in sizes.items():
            rows_by[split] = subsample(read_protocol(zf, split), nb, ns)
        for split, rows in rows_by.items():
            src = "train" if split == "train_big" else split
            missing = extract(zf, rows, src, work / split)
            rows_by[split] = [r for r in rows if (work / split / f"{r['id']}.flac").exists()]
            print(split, "kept files", len(rows_by[split]), "missing", missing, flush=True)
    data = {}
    for split, rows in rows_by.items():
        X, kept = lfcc_matrix(rows, work / split, work / f"{split}_lfcc.npz")
        data[split] = (X, kept)
        print(split, "lfcc", X.shape, "dropped", len(rows) - len(kept), flush=True)
    Xtr, tr_rows = data["train_big"]
    ytr = np.array([r["label"] for r in tr_rows])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9

    def norm(X):
        return np.clip((X - mu) / sd, -6, 6)
    Xdv, dv_rows = data["dev"]; ydv = np.array([r["label"] for r in dv_rows])
    Xev, ev_rows = data["eval"]; yev = np.array([r["label"] for r in ev_rows])
    members = []
    hidden_cycle = [128, 64, 256, 128, 64, 256, 128, 128]  # ensemble diversity
    for s in range(args.seeds):
        hidden = hidden_cycle[s % len(hidden_cycle)]
        auc, params = train_member(norm(Xtr), ytr, norm(Xdv), ydv, seed=s, hidden=hidden)
        members.append(params)
        print("member", s, "hidden", hidden, "dev auc", round(auc, 4), flush=True)
    pdv = np.mean([predict_member(p, norm(Xdv)) for p in members], 0)
    pev = np.mean([predict_member(p, norm(Xev)) for p in members], 0)
    dsp_ck = json.loads(Path("checkpoints/audio_dsp_logreg_asvspoof2019.json").read_text())
    zdv = dsp_z(dv_rows, work / "dev", dsp_ck, work / "dev_features.json")
    zev = dsp_z(ev_rows, work / "eval", dsp_ck, work / "eval_features.json")
    fused_dv = logit(pdv) + FUSION_W_DSP * zdv
    fused_ev = logit(pev) + FUSION_W_DSP * zev
    a, b = platt_fit(fused_dv, ydv)
    score_dv = 1 / (1 + np.exp(-(a * fused_dv + b)))
    score_ev = 1 / (1 + np.exp(-(a * fused_ev + b)))
    thr = eer_with_threshold(score_dv.tolist(), ydv.tolist())["threshold"]
    dsp_thr = dsp_ck["dev_threshold"]

    def sig(z):
        return (1 / (1 + np.exp(-z))).tolist()
    per_attack = {}
    for atk in sorted({r["attack"] for r in ev_rows if r["label"] == 1}):
        idx = [i for i, r in enumerate(ev_rows) if r["label"] == 0 or r["attack"] == atk]
        per_attack[atk] = {
            "spoof_n": int(sum(yev[i] for i in idx)),
            "fused_auc": metrics([score_ev[i] for i in idx], [yev[i] for i in idx])["roc_auc"],
            "lfcc_mlp_auc": metrics([pev[i] for i in idx], [yev[i] for i in idx])["roc_auc"],
            "dsp_logreg_auc": metrics([sig(zev)[i] for i in idx], [yev[i] for i in idx])["roc_auc"]}
    result = {
        "benchmark": "ASVspoof 2019 LA (seed-42 dev/eval subsample, enlarged train)",
        "dataset_license": "ODC-By 1.0 (Edinburgh DataShare, handle 10283/3336)",
        "protocol": {"seed": 42, "dev_n": len(dv_rows), "eval_n": len(ev_rows),
                     "train_n": len(tr_rows),
                     "train_bonafide": int((ytr == 0).sum()),
                     "train_spoof": int((ytr == 1).sum()),
                     "train_per_attack_cap": args.per_attack,
                     "eval_attacks_unseen_in_train": True,
                     "full_official_eval": False,
                     "fusion": f"logit_mlp + {FUSION_W_DSP} * dsp_logreg_z "
                               "(leave-one-attack-out stacking ratio)",
                     "calibration": "Platt on dev", "threshold_from": "dev EER point"},
        "dev": {"fused": metrics(score_dv.tolist(), ydv.tolist(), thr),
                "lfcc_mlp": metrics(pdv.tolist(), ydv.tolist()),
                "dsp_logreg": metrics(sig(zdv), ydv.tolist(), dsp_thr)},
        "eval": {"fused": metrics(score_ev.tolist(), yev.tolist(), thr),
                 "lfcc_mlp": metrics(pev.tolist(), yev.tolist()),
                 "dsp_logreg": metrics(sig(zev), yev.tolist(), dsp_thr),
                 "fused_auc_cluster_bootstrap_ci": group_bootstrap_ci(
                     score_ev.tolist(), yev.tolist(),
                     [r["speaker"] for r in ev_rows], rounds=200),
                 "per_attack": per_attack},
        "runtime_s": round(time.time() - t0, 1),
        "limitations": ["Subsample eval, not full 71k; English TTS/VC spoofing "
                        "only; LFCC-MLP is not AASIST/RawNet2/wav2vec; scores "
                        "are evidence indicators, not proof."],
    }
    out = Path("benchmarks/asvspoof2019_la_lfcc_results.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    def enc(W):
        return base64.b64encode(W.astype("<f2").tobytes()).decode()
    ck = {"model": "lfcc-mlp-ensemble+dsp-fusion-asvspoof2019-la",
          "feature_dim": FEATURE_DIM, "mu": mu.tolist(), "sd": sd.tolist(),
          "members": [{"W1_b64_f16": enc(p[0]), "W1_shape": list(p[0].shape),
                       "b1": p[1].tolist(),
                       "W2_b64_f16": enc(p[2]), "W2_shape": list(p[2].shape),
                       "b2": p[3].tolist()} for p in members],
          "dsp": {k: dsp_ck[k] for k in ("features", "mu", "sd", "w", "b")},
          "fusion": {"w_mlp": 1.0, "w_dsp": FUSION_W_DSP, "bias": 0.0},
          "platt": {"a": a, "b": b}, "dev_threshold": thr,
          "training": result["protocol"],
          "eval_metrics": {k: result["eval"]["fused"][k]
                           for k in ("roc_auc", "eer", "average_precision")},
          "license_note": "Trained on ASVspoof 2019 LA (ODC-By 1.0); attribution required."}
    ck_path = Path("checkpoints/audio_lfcc_mlp_asvspoof2019.json")
    ck_path.write_text(json.dumps(ck))
    print(json.dumps({"checkpoint_sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
                      "dev_fused_auc": result["dev"]["fused"]["roc_auc"],
                      "eval_fused_auc": result["eval"]["fused"]["roc_auc"],
                      "eval_fused_eer": result["eval"]["fused"]["eer"],
                      "eval_mlp_auc": result["eval"]["lfcc_mlp"]["roc_auc"],
                      "eval_mlp_eer": result["eval"]["lfcc_mlp"]["eer"],
                      "eval_dsp_auc": result["eval"]["dsp_logreg"]["roc_auc"],
                      "eval_dsp_eer": result["eval"]["dsp_logreg"]["eer"]}, indent=2))


if __name__ == "__main__":
    main()
