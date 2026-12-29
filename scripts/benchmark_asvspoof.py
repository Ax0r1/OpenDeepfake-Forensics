#!/usr/bin/env python3
"""Real benchmark on ASVspoof 2019 LA (ODC-By 1.0, Edinburgh DataShare).

Protocol (anti-self-deception):
- Official LA train/dev/eval partitions are respected. Eval attacks
  (A07-A19) are unseen in training by design of the challenge.
- Deterministic stratified subsample (seed 42) for CPU feasibility:
  train 1000 bonafide + 1000 spoof, dev 300+300, eval 500+500.
  Subsample sizes are reported; this is NOT the full official eval.
- Two systems: (1) shipped DSP heuristic score (analyze_audio),
  (2) logistic regression trained here on DSP features from the train
  subsample, Platt-calibrated on dev, threshold from dev EER point.
  Eval is touched once, after freezing both.
- Metrics from opendeepfake.evaluation; cluster bootstrap by speaker.
No numbers are written unless computed from the downloaded archive.
"""
import argparse, hashlib, json, math, random, struct, subprocess, sys, time, zipfile, zlib
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opendeepfake.detectors.audio import analyze_audio, features  # noqa: E402
from opendeepfake.evaluation import metrics, eer_with_threshold, group_bootstrap_ci  # noqa: E402

FEATURES = ["voiced_ratio", "spectral_flatness_mean", "spectral_flatness_std",
            "centroid_mean_hz", "centroid_cv", "mel_delta_std",
            "pitch_jitter", "rms", "duration_s"]


class RemoteZip:
    """Range-request reader for a remote ZIP64 archive: fetches only the
    central directory and the selected entries, never the whole archive."""
    def __init__(self, url, size):
        self.url, self.size = url, size
        tail = self._rng(size - 200000, size - 1)
        i = tail.rfind(b"PK\x06\x07")
        off = struct.unpack("<IIQI", tail[i:i+20])[2]
        rec = self._rng(off, off + 55)
        n, cdsize, cdoff = struct.unpack("<IQHHIIQQQQ", rec[:56])[7:10]
        cd = self._rng(cdoff, cdoff + cdsize - 1)
        self.entries = {}
        pos = 0
        while pos + 46 <= len(cd) and cd[pos:pos+4] == b"PK\x01\x02":
            f = struct.unpack("<IHHHHHHIIIHHHHHII", cd[pos:pos+46])
            method, csize, usize = f[4], f[8], f[9]
            nlen, elen, comlen, lho = f[10], f[11], f[12], f[16]
            name = cd[pos+46:pos+46+nlen].decode()
            extra = cd[pos+46+nlen:pos+46+nlen+elen]
            j = 0
            while j + 4 <= len(extra):
                tag, ln = struct.unpack("<HH", extra[j:j+4])
                body = extra[j+4:j+4+ln]
                if tag == 1:
                    k = 0
                    if usize == 0xffffffff:
                        usize = struct.unpack("<Q", body[k:k+8])[0]; k += 8
                    if csize == 0xffffffff:
                        csize = struct.unpack("<Q", body[k:k+8])[0]; k += 8
                    if lho == 0xffffffff:
                        lho = struct.unpack("<Q", body[k:k+8])[0]
                j += 4 + ln
            self.entries[name] = (method, csize, usize, lho)
            pos += 46 + nlen + elen + comlen
        assert len(self.entries) == n, (len(self.entries), n)

    def _rng(self, start, end):
        data = subprocess.run(["curl", "-sL", "--retry", "5",
                               "--retry-all-errors", "-r",
                               f"{start}-{end}", self.url],
                              capture_output=True, timeout=300).stdout
        assert len(data) == end - start + 1, (len(data), end - start + 1)
        return data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def namelist(self):
        return list(self.entries)

    def read(self, name):
        method, csize, usize, lho = self.entries[name]
        head = self._rng(lho, lho + 29)
        nlen, elen = struct.unpack("<HH", head[26:30])
        start = lho + 30 + nlen + elen
        raw = self._rng(start, start + csize - 1) if csize else b""
        data = zlib.decompress(raw, -15) if method == 8 else raw
        assert len(data) == usize, (name, len(data), usize)
        return data


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def read_protocol(zf, split):
    name = [n for n in zf.namelist()
            if n.endswith(f"ASVspoof2019.LA.cm.{split}.trl.txt")
            or n.endswith(f"ASVspoof2019.LA.cm.{split}.txt")
            or n.endswith(f"ASVspoof2019.LA.cm.{split}.trn.txt")]
    if not name:
        raise SystemExit(f"protocol for {split} not found in archive")
    rows = []
    for line in zf.read(name[0]).decode().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        speaker, fid, attack, key = parts[0], parts[1], parts[3], parts[4]
        rows.append({"speaker": speaker, "id": fid, "attack": attack,
                     "label": 0 if key == "bonafide" else 1})
    return rows


def subsample(rows, n_bon, n_spoof, seed=42):
    rng = random.Random(seed)
    bon = [r for r in rows if r["label"] == 0]
    spoof_by = defaultdict(list)
    for r in rows:
        if r["label"] == 1:
            spoof_by[r["attack"]].append(r)
    rng.shuffle(bon)
    chosen = bon[:n_bon]
    attacks = sorted(spoof_by)
    per = max(1, n_spoof // max(len(attacks), 1))
    spoof = []
    for a in attacks:
        lst = spoof_by[a][:]
        rng.shuffle(lst)
        spoof += lst[:per]
    rng.shuffle(spoof)
    chosen += spoof[:n_spoof]
    rng.shuffle(chosen)
    return chosen


def extract(zf, rows, split, outdir):
    index = {Path(n).stem: n for n in zf.namelist()
             if f"_LA_{split}/flac/" in n and n.endswith(".flac")}
    outdir.mkdir(parents=True, exist_ok=True)
    missing = 0
    todo = []
    for r in rows:
        src = index.get(r["id"])
        if not src:
            missing += 1
            r["path"] = None
            continue
        dest = outdir / f"{r['id']}.flac"
        r["path"] = str(dest)
        if not dest.exists():
            todo.append((src, dest))
    from concurrent.futures import ThreadPoolExecutor
    def fetch(item):
        src, dest = item
        dest.write_bytes(zf.read(src))
    with ThreadPoolExecutor(max_workers=32) as ex:
        list(ex.map(fetch, todo))
    return missing


def _feat_one(r):
    if not r.get("path"):
        return None
    try:
        f = features(r["path"])
        heur = analyze_audio(r["path"])
    except Exception as e:  # noqa: BLE001
        r["error"] = type(e).__name__
        return None
    r["x"] = [float(f[k]) for k in FEATURES]
    r["heuristic_score"] = heur.score
    return r


def featurize(rows, cache_path=None):
    cache = {}
    if cache_path and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text())
    todo = []
    for r in rows:
        if r["id"] in cache:
            r.update(cache[r["id"]])
        else:
            todo.append(r)
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=4) as ex:
            done = [r for r in ex.map(_feat_one, todo) if r]
        by_id = {r["id"]: r for r in rows}
        for r in done:
            cache[r["id"]] = {"x": r["x"], "heuristic_score": r["heuristic_score"]}
            by_id[r["id"]].update(cache[r["id"]])
        if cache_path:
            Path(cache_path).write_text(json.dumps(cache))
    return [r for r in rows if "x" in r]


def train_logreg(rows, epochs=300, lr=0.1, l2=1e-3):
    import numpy as np
    X = np.array([r["x"] for r in rows], dtype=float)
    y = np.array([r["label"] for r in rows], dtype=float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xn = np.clip((X - mu) / sd, -6, 6)
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(Xn @ w + b)))
        g = p - y
        w -= lr * (Xn.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": float(b)}


def predict(model, rows):
    import numpy as np
    X = np.array([r["x"] for r in rows], dtype=float)
    Xn = np.clip((X - np.array(model["mu"])) / np.array(model["sd"]), -6, 6)
    z = Xn @ np.array(model["w"]) + model["b"]
    return (1 / (1 + np.exp(-z))).tolist(), z.tolist()


def platt_fit(z, y):
    import numpy as np
    z = np.array(z); y = np.array(y, dtype=float)
    a, b = 1.0, 0.0
    for _ in range(200):
        p = 1 / (1 + np.exp(-(a * z + b)))
        g = p - y
        a -= 0.05 * float((g * z).mean())
        b -= 0.05 * float(g.mean())
    return float(a), float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=None)
    ap.add_argument("--url", default=None, help="remote LA.zip URL (range subset)")
    ap.add_argument("--url-size", type=int, default=7640952520)
    ap.add_argument("--work", default="/tmp/odf_bench/data")
    ap.add_argument("--out", default="benchmarks/asvspoof2019_la_results.json")
    args = ap.parse_args()
    t0 = time.time()
    archive_sha = sha256_file(args.zip) if args.zip else "remote-range-subset"
    sizes = {"train": (1000, 1000), "dev": (300, 300), "eval": (500, 500)}
    data = {}
    zf_ctx = zipfile.ZipFile(args.zip) if args.zip else RemoteZip(args.url, args.url_size)
    with zf_ctx as zf:
        for split, (nb, ns) in sizes.items():
            rows = subsample(read_protocol(zf, split), nb, ns)
            missing = extract(zf, rows, split, Path(args.work) / split)
            kept = featurize(rows, Path(args.work) / f"{split}_features.json")
            data[split] = kept
            print(split, "kept", len(kept), "missing", missing,
                  "bonafide", sum(1 - r["label"] for r in kept),
                  "spoof", sum(r["label"] for r in kept), flush=True)
    model = train_logreg(data["train"])
    _, dev_z = predict(model, data["dev"])
    a, b = platt_fit(dev_z, [r["label"] for r in data["dev"]])
    dev_scores = [1 / (1 + math.exp(-(a * z + b))) for z in dev_z]
    dev_labels = [r["label"] for r in data["dev"]]
    dev_thr = eer_with_threshold(dev_scores, dev_labels)["threshold"]
    heur_dev = [r["heuristic_score"] for r in data["dev"]]
    heur_thr = eer_with_threshold(heur_dev, dev_labels)["threshold"]

    ev = data["eval"]
    labels = [r["label"] for r in ev]
    speakers = [r["speaker"] for r in ev]
    _, ev_z = predict(model, ev)
    logreg_scores = [1 / (1 + math.exp(-(a * z + b))) for z in ev_z]
    heur_scores = [r["heuristic_score"] for r in ev]
    per_attack = {}
    for atk in sorted({r["attack"] for r in ev if r["label"] == 1}):
        idx = [i for i, r in enumerate(ev) if r["label"] == 0 or r["attack"] == atk]
        if len({labels[i] for i in idx}) == 2:
            per_attack[atk] = {
                "spoof_n": sum(labels[i] for i in idx),
                "logreg_auc": metrics([logreg_scores[i] for i in idx],
                                      [labels[i] for i in idx])["roc_auc"],
                "heuristic_auc": metrics([heur_scores[i] for i in idx],
                                         [labels[i] for i in idx])["roc_auc"]}
    result = {
        "benchmark": "ASVspoof 2019 LA (subsampled, official partitions)",
        "dataset_license": "ODC-By 1.0 (Edinburgh DataShare, handle 10283/3336)",
        "archive_sha256": archive_sha,
        "protocol": {"seed": 42, "sizes_requested": sizes,
                     "kept": {k: len(v) for k, v in data.items()},
                     "threshold_from": "dev EER point",
                     "calibration": "Platt on dev (logreg only)",
                     "eval_attacks_unseen_in_train": True,
                     "full_official_eval": False},
        "features": FEATURES,
        "logreg_checkpoint": {**model, "platt_a": a, "platt_b": b,
                              "dev_threshold": dev_thr},
        "dev": {"logreg": metrics(dev_scores, dev_labels, dev_thr),
                "heuristic": metrics(heur_dev, dev_labels, heur_thr)},
        "eval": {
            "logreg_dsp": metrics(logreg_scores, labels, dev_thr),
            "heuristic_shipped": metrics(heur_scores, labels, heur_thr),
            "logreg_auc_cluster_bootstrap_ci": group_bootstrap_ci(
                logreg_scores, labels, speakers, rounds=200),
            "heuristic_auc_cluster_bootstrap_ci": group_bootstrap_ci(
                heur_scores, labels, speakers, rounds=200),
            "per_attack": per_attack},
        "runtime_s": round(time.time() - t0, 1),
        "limitations": ["Subsample, not full 71k eval; CPU DSP features only, "
                        "no AASIST/RawNet2/wav2vec checkpoint; scores are "
                        "evidence indicators, not proof."],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    ck = Path("checkpoints/audio_dsp_logreg_asvspoof2019.json")
    ck.parent.mkdir(exist_ok=True)
    ck.write_text(json.dumps({"model": "dsp-logreg-asvspoof2019-la",
                              "features": FEATURES,
                              **result["logreg_checkpoint"],
                              "license_note": "Trained on ASVspoof 2019 LA (ODC-By 1.0); attribution required."}, indent=2))
    print(json.dumps({"eval_logreg_auc": result["eval"]["logreg_dsp"]["roc_auc"],
                      "eval_logreg_eer": result["eval"]["logreg_dsp"]["eer"],
                      "eval_heuristic_auc": result["eval"]["heuristic_shipped"]["roc_auc"],
                      "eval_heuristic_eer": result["eval"]["heuristic_shipped"]["eer"]}, indent=2))


if __name__ == "__main__":
    main()
