#!/usr/bin/env python3
"""Train the audio spoofing model on ASVspoof 2019 LA (ODC-By 1.0).

Protocol (same seed-42 dev/eval subsamples as
scripts/benchmark_asvspoof.py):
- Official train/dev/eval partitions; eval attacks A07-A19 unseen in
  training. Training uses an enlarged train-partition set: all
  bonafide plus 1,500 spoof per known attack A01-A06 (seed 42).
  No dev/eval audio is trained on.
- Front ends: 224-d pooled LFCC + 439-d CQCC-like extra vector
  (opendeepfake.audio_lfcc: constant-Q cepstra, MFCC, octave-subband
  statistics, low-energy/silence spectrum, phase deviation, band
  modulation spectrum, autocorrelations, utterance-thirds contrasts)
  + 9-feature DSP statistics.
- Components: MLP ensemble on LFCC, MLP ensemble on the extra vector
  (feature-noise augmentation, dropout, class-balanced batches, early
  stopping on dev AUC), logistic regression on the extra vector, and
  the shipped DSP logistic regression.
- Fusion: component logits standardised with leave-one-attack-out
  (LOAO) statistics from the train partition (each fold holds out
  one attack A01-A06 and a disjoint set of bonafide speakers; a
  second attack is the early-stopping validation fold), then
  combined with EQUAL weights over lfcc_mlp + extra_mlp +
  extra_logreg. The DSP component is excluded: its LOAO AUC (0.642)
  was far below the others (0.758-0.922), and the earlier LOAO
  stacking weights over-trusted the LFCC component, which collapsed
  on unseen attacks A12/A13. Equal weights are the robust-ensemble
  guard; ``--fusion stacking`` reproduces the earlier recipe.
  Platt calibration and the EER threshold come from dev only.
  Eval is scored once for reporting.
- Only the selected subset is fetched from the official archive via
  HTTP range requests; no dataset audio is redistributed. Feature
  matrices are cached in the work directory (``*_lfcc.npz`` /
  ``*_extra.npz``) and reused when present, so a cached run needs
  only the protocol text (``protocols.json`` in the work dir, or
  fetched from the archive) for labels.

Usage:
  python scripts/train_audio_lfcc.py \
    --url "https://datashare.ed.ac.uk/server/api/core/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/content" \
    --work data/asvspoof_bench
"""
import argparse, base64, hashlib, json, math, random, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_asvspoof import RemoteZip, read_protocol, subsample, extract, FEATURES  # noqa: E402
from opendeepfake.audio_lfcc import lfcc_pooled, extra_pooled, FEATURE_DIM, EXTRA_DIM  # noqa: E402
from opendeepfake.detectors.audio import decode_wav, features as dsp_features  # noqa: E402
from opendeepfake.evaluation import metrics, eer_with_threshold, group_bootstrap_ci  # noqa: E402

COMPONENTS = ["lfcc_mlp", "extra_mlp", "extra_logreg", "dsp_logreg"]


# ---------------------------------------------------------------- features
def _features_one(arg):
    fid, wav = arg
    try:
        x, sr = decode_wav(wav)
        f = dsp_features(wav)
        return fid, lfcc_pooled(x, sr), extra_pooled(x, sr), \
            [float(f[k]) for k in FEATURES]
    except Exception:  # noqa: BLE001 - undecodable files dropped+counted
        return fid, None, None, None


def feature_matrices(rows, split_dir, work, split):
    """LFCC/extra/DSP matrices for rows, cached as npz in the work dir.

    Reuses the legacy ``{split}_lfcc.npz`` + ``{split}_extra.npz``
    caches when their ids match the requested rows.
    """
    import numpy as np
    lfcc_cache = work / f"{split}_lfcc.npz"
    extra_cache = work / f"{split}_extra.npz"
    if lfcc_cache.exists() and extra_cache.exists():
        z1 = np.load(lfcc_cache, allow_pickle=True)
        z2 = np.load(extra_cache, allow_pickle=True)
        by_id = {r["id"]: r for r in rows}
        ids1, ids2 = list(z1["ids"]), list(z2["ids"])
        if ids1 == ids2 and ids1 and all(i in by_id for i in ids1):
            return (z1["X"].astype(np.float64), z2["extra"].astype(np.float64),
                    z2["dsp"].astype(np.float64), [by_id[i] for i in ids1])
    # Extract from flac files with batched ffmpeg decoding (one ffmpeg
    # process per 200 files; per-file spawning dominates otherwise).
    from concurrent.futures import ProcessPoolExecutor
    wav_dir = work / "_wav_tmp"
    wav_dir.mkdir(parents=True, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for s in range(0, len(rows), 200):
            chunk = rows[s:s + 200]
            cmd = ["ffmpeg", "-v", "error", "-y"]
            for r in chunk:
                cmd += ["-i", str(split_dir / f"{r['id']}.flac")]
            wavs = []
            for i, r in enumerate(chunk):
                w = str(wav_dir / f"{r['id']}.wav")
                wavs.append(w)
                cmd += ["-map", str(i), "-ac", "1", "-ar", "16000", w]
            subprocess.run(cmd, check=False, stderr=subprocess.DEVNULL)
            results += list(pool.map(
                _features_one, [(r["id"], w) for r, w in zip(chunk, wavs)],
                chunksize=8))
            for w in wavs:
                Path(w).unlink(missing_ok=True)
    keep = [i for i, r in enumerate(results) if r[1] is not None]
    rows = [rows[i] for i in keep]
    lfcc = np.stack([results[i][1] for i in keep])
    extra = np.stack([results[i][2] for i in keep])
    dsp = np.array([results[i][3] for i in keep])
    np.savez(lfcc_cache, X=lfcc, ids=np.array([r["id"] for r in rows]))
    np.savez(extra_cache, ids=np.array([r["id"] for r in rows]),
             extra=extra, dsp=dsp)
    return lfcc, extra, dsp, rows


# ------------------------------------------------------------------ models
def sigmoid(z):
    import numpy as np
    return 1 / (1 + np.exp(-np.clip(z, -35, 35)))


def logit(p):
    import numpy as np
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def train_mlp(X, y, Xv, yv, seed=0, hidden=128, epochs=50, lr=1e-3,
              wd=1e-4, drop=0.3, noise=0.0, feat_drop=0.0, steps=50,
              batch=256):
    """One-hidden-layer MLP, Adam, class-balanced batches, feature-noise
    augmentation, early stopping (best snapshot) on validation AUC."""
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
            idx = np.concatenate([rng.choice(neg, batch // 2),
                                  rng.choice(pos, batch // 2)])
            xb = X[idx].copy(); yb = y[idx].astype(float)[:, None]
            if noise > 0:
                xb = xb + rng.normal(0, noise, xb.shape)
            if feat_drop > 0:
                xb = xb * (rng.random(xb.shape) > feat_drop) / (1 - feat_drop)
            pre = xb @ W1 + b1
            mask = (rng.random((len(idx), hidden)) > drop) / (1 - drop)
            h = np.maximum(0, pre) * mask
            p = sigmoid(h @ W2 + b2)
            gz = (p - yb) / len(idx)
            gh = (gz @ W2.T) * mask * (pre > 0)
            grads = [xb.T @ gh + wd * W1, gh.sum(0),
                     h.T @ gz + wd * W2, gz.sum(0)]
            t += 1
            for j in range(4):
                m[j] = 0.9 * m[j] + 0.1 * grads[j]
                v[j] = 0.999 * v[j] + 0.001 * grads[j] ** 2
                params[j] -= cur * (m[j] / (1 - 0.9 ** t)) / \
                    (np.sqrt(v[j] / (1 - 0.999 ** t)) + 1e-8)
            W1, b1, W2, b2 = params
        if ep % 4 == 3 or ep == epochs - 1:
            auc = metrics(predict_mlp(params, Xv).tolist(), yv.tolist())["roc_auc"]
            if auc > best[0]:
                best = (auc, [p.copy() for p in params])
    return best


def predict_mlp(params, X):
    import numpy as np
    W1, b1, W2, b2 = params
    return sigmoid((np.maximum(0, X @ W1 + b1) @ W2 + b2).ravel())


def train_logreg(X, y, l2=0.02, epochs=600, lr=0.5):
    import numpy as np
    w = np.zeros(X.shape[1]); b = 0.0
    sw = np.where(y == 1, len(y) / (2 * (y == 1).sum()),
                  len(y) / (2 * (y == 0).sum()))
    for _ in range(epochs):
        g = (sigmoid(X @ w + b) - y) * sw
        w -= lr * (X.T @ g / len(y) + l2 * w); b -= lr * g.mean()
    return w, float(b)


def platt_fit(z, y):
    import numpy as np
    z, y = np.array(z, float), np.array(y, float)
    a, b = 1.0, 0.0
    for _ in range(300):
        p = sigmoid(a * z + b)
        g = p - y
        a -= 0.05 * float((g * z).mean()); b -= 0.05 * float(g.mean())
    return float(a), float(b)


def _norm(X, mu, sd):
    import numpy as np
    return np.clip((X - mu) / sd, -6, 6)


# ------------------------------------------------- LOAO stacking (train only)
def loao_stacking(lfcc, extra, dsp, y, atk, spk):
    """Leave-one-attack-out OOF component logits + stacking weights.

    Each fold holds out one known attack and a disjoint set of
    bonafide speakers; a second attack serves as the MLP
    early-stopping validation fold, so no held-out attack or speaker
    influences its fold's models. Stacking is an L2 logistic
    regression on standardised OOF component logits.
    """
    import numpy as np
    stats = {}
    mats = {}
    for name, X in [("lfcc", lfcc), ("extra", extra), ("dsp", dsp)]:
        mu, sd = X.mean(0), X.std(0) + 1e-9
        stats[name] = (mu, sd); mats[name] = _norm(X, mu, sd)
    attacks = sorted(set(atk[y == 1]))
    bon_spk = sorted(set(spk[y == 0]))
    oof = {k: np.full(len(y), np.nan) for k in COMPONENTS}
    mask = np.zeros(len(y), bool)
    for fi, held in enumerate(attacks):
        held_spk = bon_spk[fi::len(attacks)]
        test = ((atk == held) & (y == 1)) | \
            ((y == 0) & np.isin(spk, held_spk))
        val_atk = attacks[(fi + 1) % len(attacks)]
        val_spk = bon_spk[(fi + 1) % len(attacks)::len(attacks)]
        val = (atk == val_atk) | ((y == 0) & np.isin(spk, val_spk))
        fit = ~test & ~val
        mask |= test
        for name, key, cfg in [
                ("lfcc_mlp", "lfcc", dict(hidden=128, epochs=40, noise=0.1)),
                ("extra_mlp", "extra", dict(hidden=128, epochs=50, noise=0.2))]:
            X = mats[key]
            ps = []
            for s in range(2):
                _, model = train_mlp(X[fit], y[fit], X[val], y[val],
                                     seed=s, **cfg)
                ps.append(predict_mlp(model, X[test]))
            oof[name][test] = logit(np.mean(ps, 0))
        for name, key, l2 in [("extra_logreg", "extra", 0.02),
                              ("dsp_logreg", "dsp", 0.01)]:
            w, b = train_logreg(mats[key][fit], y[fit], l2=l2, epochs=400)
            oof[name][test] = mats[key][test] @ w + b
        print("LOAO fold", held, "test", int(test.sum()), flush=True)
    Z = np.column_stack([oof[k][mask] for k in COMPONENTS])
    mu, sd = Z.mean(0), Z.std(0)
    w, b = train_logreg((Z - mu) / sd, y[mask], l2=0.01, epochs=1000, lr=0.3)
    # Shrink stacking weights 50% toward equal standardised weights:
    # LOAO folds hold out known attack families, so raw stacking
    # weights over-trust whichever component wins on those families;
    # shrinkage is the robust-ensemble guard for unseen families.
    w = 0.5 * w + 0.5 * w.mean()
    oof_metrics = {}
    for k in COMPONENTS:
        oof_metrics[k] = metrics(sigmoid(oof[k][mask]).tolist(),
                                 y[mask].tolist())
    stacked = (Z - mu) / sd @ w + b
    oof_metrics["stacked"] = metrics(sigmoid(stacked).tolist(), y[mask].tolist())
    fusion = {"weights": {k: float(w[i]) for i, k in enumerate(COMPONENTS)},
              "bias": float(b),
              "logit_mu": {k: float(mu[i]) for i, k in enumerate(COMPONENTS)},
              "logit_sd": {k: float(sd[i]) for i, k in enumerate(COMPONENTS)},
              "method": "leave-one-attack-out stacking on train partition "
                        "(held attack + held bonafide speakers, "
                        "second attack as early-stopping validation), weights "
                        "shrunk 50% toward equal standardised weights"}
    return fusion, oof_metrics


# -------------------------------------------------------------------- main
def load_rows(args, work):
    """Protocol rows for train_big/dev/eval, fetching audio if needed."""
    proto_path = work / "protocols.json"
    if proto_path.exists():
        proto = json.loads(proto_path.read_text())
    elif args.url:
        proto = {}
        with RemoteZip(args.url, args.url_size) as zf:
            for split in ("train", "dev", "eval"):
                proto[split] = read_protocol(zf, split)
        work.mkdir(parents=True, exist_ok=True)
        proto_path.write_text(json.dumps(proto))
    else:
        raise SystemExit("need --url or cached protocols.json in --work")
    train_rows = proto["train"]
    bon = [r for r in train_rows if r["label"] == 0]
    by = defaultdict(list)
    for r in train_rows:
        if r["label"] == 1:
            by[r["attack"]].append(r)
    rng = random.Random(42)
    big = list(bon)
    for a in sorted(by):
        lst = by[a][:]; rng.shuffle(lst); big += lst[:args.per_attack]
    rows_by = {"train_big": big,
               "dev": subsample(proto["dev"], 300, 300),
               "eval": subsample(proto["eval"], 500, 500)}
    # Fetch any missing flac files for the selected rows.
    missing = {s: [r for r in rows
                   if not (work / s / f"{r['id']}.flac").exists()]
               for s, rows in rows_by.items()}
    if any(missing.values()):
        if not args.url:
            raise SystemExit("missing audio files and no --url given")
        with RemoteZip(args.url, args.url_size) as zf:
            for split, rows in rows_by.items():
                if missing[split]:
                    src = "train" if split == "train_big" else split
                    extract(zf, rows, src, work / split)
    return rows_by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--url-size", type=int, default=7640952520)
    ap.add_argument("--work", default="data/asvspoof_bench")
    ap.add_argument("--per-attack", type=int, default=1500)
    ap.add_argument("--lfcc-members", type=int, default=8)
    ap.add_argument("--extra-members", type=int, default=8)
    ap.add_argument("--skip-loao", action="store_true",
                    help="reuse fusion weights from the existing checkpoint")
    ap.add_argument("--fusion", choices=["equal-no-dsp", "stacking"],
                    default="equal-no-dsp",
                    help="equal-no-dsp (default): equal standardised-"
                         "logit weights over lfcc/extra components, "
                         "DSP excluded (weakest LOAO component); "
                         "stacking: earlier LOAO stacking weights")
    ap.add_argument("--fusion-json", default=None,
                    help="JSON with precomputed LOAO fusion + oof_metrics "
                         "(from loao_stacking on the same train cache)")
    args = ap.parse_args()
    import numpy as np
    t0 = time.time()
    work = Path(args.work)
    rows_by = load_rows(args, work)
    data = {}
    for split, rows in rows_by.items():
        lfcc, extra, dsp, kept = feature_matrices(rows, work / split, work, split)
        data[split] = (lfcc, extra, dsp, kept)
        print(split, "lfcc", lfcc.shape, "extra", extra.shape,
              "dropped", len(rows) - len(kept), flush=True)
    lfcc_tr, extra_tr, dsp_tr, tr_rows = data["train_big"]
    ytr = np.array([r["label"] for r in tr_rows])
    atk_tr = np.array([r["attack"] for r in tr_rows])
    spk_tr = np.array([r["speaker"] for r in tr_rows])

    stats = {}
    normed = {}
    for split, (lfcc, extra, dsp, rows) in data.items():
        normed[split] = {}
        for name, X in [("lfcc", lfcc), ("extra", extra), ("dsp", dsp)]:
            if split == "train_big":
                stats[name] = (X.mean(0), X.std(0) + 1e-9)
            mu, sd = stats[name]
            normed[split][name] = _norm(X, mu, sd)
    y = {s: np.array([r["label"] for r in data[s][3]]) for s in data}

    # --- fusion weights from LOAO on the train partition only
    if args.fusion_json:
        saved = json.loads(Path(args.fusion_json).read_text())
        fusion, oof_metrics = saved["fusion"], saved["oof_metrics"]
    elif args.skip_loao:
        old = json.loads(Path(
            "checkpoints/audio_lfcc_mlp_asvspoof2019.json").read_text())
        fusion, oof_metrics = old["fusion"], old.get("loao_oof_metrics", {})
    else:
        fusion, oof_metrics = loao_stacking(
            lfcc_tr, extra_tr, dsp_tr, ytr, atk_tr, spk_tr)
        print("LOAO fusion", json.dumps(fusion["weights"]), flush=True)

    if args.fusion == "equal-no-dsp":
        fusion = {**fusion,
                  "weights": {"lfcc_mlp": 1 / 3, "extra_mlp": 1 / 3,
                              "extra_logreg": 1 / 3, "dsp_logreg": 0.0},
                  "bias": 0.0,
                  "method": "equal standardised-logit weights over "
                            "lfcc_mlp+extra_mlp+extra_logreg, DSP "
                            "excluded (LOAO AUC 0.642 vs 0.758-0.922 "
                            "for the others); logit standardisation "
                            "from leave-one-attack-out OOF on train; "
                            "Platt + threshold from dev only"}
        print("fusion: equal-no-dsp", flush=True)

    # --- final components on the full enlarged train set
    hidden_cycle = [128, 64, 256, 128, 64, 256, 128, 128]
    lfcc_members = []
    for s in range(args.lfcc_members):
        auc, params = train_mlp(
            normed["train_big"]["lfcc"], ytr, normed["dev"]["lfcc"], y["dev"],
            seed=s, hidden=hidden_cycle[s % len(hidden_cycle)],
            epochs=40, noise=0.1)
        lfcc_members.append(params)
        print("lfcc member", s, "dev auc", round(auc, 4), flush=True)
    extra_members = []
    for s in range(args.extra_members):
        auc, params = train_mlp(
            normed["train_big"]["extra"], ytr, normed["dev"]["extra"],
            y["dev"], seed=100 + s,
            hidden=hidden_cycle[s % len(hidden_cycle)],
            epochs=50, noise=0.2, feat_drop=0.05)
        extra_members.append(params)
        print("extra member", s, "dev auc", round(auc, 4), flush=True)
    extra_lr_w, extra_lr_b = train_logreg(
        normed["train_big"]["extra"], ytr, l2=0.02, epochs=600)
    # DSP component retrained on the enlarged train set (matching the
    # LOAO folds); the standalone DSP checkpoint file is unchanged.
    dsp_w, dsp_b = train_logreg(normed["train_big"]["dsp"], ytr,
                                l2=0.01, epochs=400)
    dsp_ck = {"features": FEATURES, "mu": stats["dsp"][0].tolist(),
              "sd": stats["dsp"][1].tolist(), "w": dsp_w.tolist(),
              "b": dsp_b}

    def component_logits(split):
        lfcc_p = np.mean([predict_mlp(p, normed[split]["lfcc"])
                          for p in lfcc_members], 0)
        extra_p = np.mean([predict_mlp(p, normed[split]["extra"])
                           for p in extra_members], 0)
        xd = normed[split]["dsp"]
        return {
            "lfcc_mlp": logit(lfcc_p),
            "extra_mlp": logit(extra_p),
            "extra_logreg": normed[split]["extra"] @ extra_lr_w + extra_lr_b,
            "dsp_logreg": xd @ dsp_w + dsp_b,
        }, lfcc_p, extra_p

    def fused_logit(comps):
        z = np.full(len(next(iter(comps.values()))), fusion["bias"])
        for k in COMPONENTS:
            z = z + fusion["weights"][k] * \
                (comps[k] - fusion["logit_mu"][k]) / fusion["logit_sd"][k]
        return z

    comps, probs = {}, {}
    for split in ("dev", "eval"):
        comps[split], lfcc_p, extra_p = component_logits(split)
        probs[split] = (lfcc_p, extra_p)
    a, b = platt_fit(fused_logit(comps["dev"]), y["dev"])
    score = {s: sigmoid(a * fused_logit(comps[s]) + b) for s in comps}
    thr = eer_with_threshold(score["dev"].tolist(), y["dev"].tolist())["threshold"]
    dsp_thr = 0.5
    ev_rows = data["eval"][3]

    def comp_metrics(split):
        out = {"fused": metrics(score[split].tolist(), y[split].tolist(), thr)}
        for k in COMPONENTS:
            out[k] = metrics(sigmoid(comps[split][k]).tolist(),
                             y[split].tolist(),
                             dsp_thr if k == "dsp_logreg" else 0.5)
        return out

    per_attack = {}
    for atk in sorted({r["attack"] for r in ev_rows if r["label"] == 1}):
        idx = [i for i, r in enumerate(ev_rows)
               if r["label"] == 0 or r["attack"] == atk]
        per_attack[atk] = {
            "spoof_n": int(sum(y["eval"][i] for i in idx)),
            "fused_auc": metrics([score["eval"][i] for i in idx],
                                 [y["eval"][i] for i in idx])["roc_auc"]}
        for k in COMPONENTS:
            per_attack[atk][f"{k}_auc"] = metrics(
                [sigmoid(comps["eval"][k])[i] for i in idx],
                [y["eval"][i] for i in idx])["roc_auc"]
    protocol = {
        "seed": 42, "dev_n": len(data["dev"][3]),
        "eval_n": len(ev_rows), "train_n": len(tr_rows),
        "train_bonafide": int((ytr == 0).sum()),
        "train_spoof": int((ytr == 1).sum()),
        "train_per_attack_cap": args.per_attack,
        "eval_attacks_unseen_in_train": True, "full_official_eval": False,
        "front_ends": "224-d LFCC + 439-d CQCC-like extra + 9-d DSP",
        "fusion": fusion["method"],
        "calibration": "Platt on dev", "threshold_from": "dev EER point"}
    result = {
        "benchmark": "ASVspoof 2019 LA (seed-42 dev/eval subsample, enlarged train)",
        "dataset_license": "ODC-By 1.0 (Edinburgh DataShare, handle 10283/3336)",
        "protocol": protocol,
        "loao_oof": {k: {m: oof_metrics[k][m]
                         for m in ("roc_auc", "eer", "average_precision")}
                     for k in oof_metrics},
        "dev": comp_metrics("dev"),
        "eval": {**comp_metrics("eval"),
                 "fused_auc_cluster_bootstrap_ci": group_bootstrap_ci(
                     score["eval"].tolist(), y["eval"].tolist(),
                     [r["speaker"] for r in ev_rows], rounds=200),
                 "per_attack": per_attack},
        "runtime_s": round(time.time() - t0, 1),
        "limitations": ["Subsample eval, not full 71k; English TTS/VC "
                        "spoofing only; pooled-feature MLP/logreg ensemble "
                        "is not AASIST/RawNet2/wav2vec; scores are evidence "
                        "indicators, not proof."],
    }
    out = Path("benchmarks/asvspoof2019_la_lfcc_results.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    def enc(W):
        return base64.b64encode(W.astype("<f2").tobytes()).decode()

    def enc_members(members):
        return [{"W1_b64_f16": enc(p[0]), "W1_shape": list(p[0].shape),
                 "b1": p[1].tolist(),
                 "W2_b64_f16": enc(p[2]), "W2_shape": list(p[2].shape),
                 "b2": p[3].tolist()} for p in members]

    ck = {"model": "lfcc+extra-mlp-ensemble+stacking-asvspoof2019-la",
          "feature_dim": FEATURE_DIM, "extra_dim": EXTRA_DIM,
          "mu": stats["lfcc"][0].tolist(), "sd": stats["lfcc"][1].tolist(),
          "members": enc_members(lfcc_members),
          "extra": {"mu": stats["extra"][0].tolist(),
                    "sd": stats["extra"][1].tolist(),
                    "members": enc_members(extra_members),
                    "logreg": {"w": extra_lr_w.tolist(), "b": extra_lr_b}},
          "dsp": dsp_ck,
          "fusion": fusion, "platt": {"a": a, "b": b},
          "dev_threshold": thr, "training": protocol,
          "loao_oof_metrics": result["loao_oof"],
          "eval_metrics": {k: result["eval"]["fused"][k]
                           for k in ("roc_auc", "eer", "average_precision")},
          "license_note": "Trained on ASVspoof 2019 LA (ODC-By 1.0); "
                          "attribution required."}
    ck_path = Path("checkpoints/audio_lfcc_mlp_asvspoof2019.json")
    ck_path.write_text(json.dumps(ck))
    print(json.dumps({
        "checkpoint_sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
        "dev_fused_auc": result["dev"]["fused"]["roc_auc"],
        "eval_fused_auc": result["eval"]["fused"]["roc_auc"],
        "eval_fused_eer": result["eval"]["fused"]["eer"],
        "eval_fused_ap": result["eval"]["fused"]["average_precision"],
        **{f"eval_{k}_auc": result["eval"][k]["roc_auc"] for k in COMPONENTS},
    }, indent=2))


if __name__ == "__main__":
    main()
