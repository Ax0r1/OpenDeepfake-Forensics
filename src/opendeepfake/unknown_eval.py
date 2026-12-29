"""Unknown-generator evaluation framework (LOGO / cross-dataset / unseen
manipulation / robustness / OOD). Interfaces only where data is absent:
every protocol returns NOT_RUN with an exact reason instead of inventing
results. Rows: dicts with score, label, generator, dataset, manipulation,
ood_score (optional). Scores must come from a model that did not train on
the evaluated partition - the caller records that in the manifest."""
from __future__ import annotations
from .evaluation import metrics, roc_auc

def _group_metrics(rows, key):
    groups = {}
    for r in rows:
        groups.setdefault(r.get(key, "unknown"), []).append(r)
    out = {}
    for g, rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        labels = [int(r["label"]) for r in rs]
        out[str(g)] = (metrics([float(r["score"]) for r in rs], labels)
                       if len(set(labels)) > 1 else
                       {"status": "NOT_RUN", "reason": "single-class group", "samples": len(rs)})
    return out

def leave_one_generator_out(rows):
    if not rows:
        return {"status": "NOT_RUN", "reason": "no labelled rows supplied (dataset unavailable/unlicensed)"}
    gens = sorted({r.get("generator", "unknown") for r in rows}, key=str)
    return {"status": "RUN", "protocol": "leave-one-generator-out",
            "note": "Each generator must be excluded from training for its fold; verify in manifest.",
            "per_held_out_generator": _group_metrics(rows, "generator"),
            "generators": [str(g) for g in gens]}

def cross_dataset(rows):
    if not rows:
        return {"status": "NOT_RUN", "reason": "no labelled rows supplied (dataset unavailable/unlicensed)"}
    return {"status": "RUN", "protocol": "cross-dataset",
            "per_dataset": _group_metrics(rows, "dataset")}

def unseen_manipulation(rows):
    if not rows:
        return {"status": "NOT_RUN", "reason": "no labelled rows supplied"}
    return {"status": "RUN", "protocol": "unseen-manipulation",
            "per_manipulation": _group_metrics(rows, "manipulation")}

def ood_evaluation(rows):
    """OOD rows: ood_score + is_ood label. AUROC of OOD detection."""
    usable = [r for r in rows if r.get("ood_score") is not None and "is_ood" in r]
    if len({int(r["is_ood"]) for r in usable}) < 2:
        return {"status": "NOT_RUN", "reason": "need in-distribution and OOD labelled rows"}
    return {"status": "RUN", "protocol": "open-set-ood",
            "ood_auroc": roc_auc([float(r["ood_score"]) for r in usable],
                                 [int(r["is_ood"]) for r in usable]),
            "samples": len(usable)}

def robustness_image(path, analyze_fn=None):
    """Real transform robustness on one image: JPEG/resize/noise/blur.
    Reports score drift; single-image drift is not a benchmark."""
    import io
    import numpy as np
    from PIL import Image, ImageFilter
    if analyze_fn is None:
        from .detectors.image import analyze_image
        analyze_fn = lambda p: analyze_image(p).score
    import tempfile, os
    base = analyze_fn(path)
    im = Image.open(path).convert("RGB")
    variants = {}
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=55); buf.seek(0)
    variants["jpeg_q55"] = Image.open(buf).convert("RGB")
    variants["resize_half"] = im.resize((max(8, im.width // 2), max(8, im.height // 2)))
    rng = np.random.default_rng(42)
    noisy = np.clip(np.asarray(im).astype(float) + rng.normal(0, 8, (im.height, im.width, 1)), 0, 255)
    variants["gaussian_noise"] = Image.fromarray(noisy.astype("uint8"))
    variants["blur"] = im.filter(ImageFilter.GaussianBlur(1.5))
    out = {"status": "RUN", "base_score": base, "variants": {}}
    with tempfile.TemporaryDirectory() as td:
        for name, v in variants.items():
            p = os.path.join(td, name + ".png"); v.save(p)
            s = analyze_fn(p)
            out["variants"][name] = {"score": s, "drift": None if s is None or base is None else round(s - base, 4)}
    out["note"] = "Single-image score drift only; not dataset robustness performance."
    return out

def full_unknown_report(rows=None):
    rows = rows or []
    return {"leave_one_generator_out": leave_one_generator_out(rows),
            "cross_dataset": cross_dataset(rows),
            "unseen_manipulation": unseen_manipulation(rows),
            "ood": ood_evaluation(rows)}
