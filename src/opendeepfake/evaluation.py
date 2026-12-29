"""Reproducible evaluation metrics (pure Python, no hidden dependencies)."""
from __future__ import annotations
import math, random

def confusion(scores, labels, threshold=0.5):
    tp = fp = tn = fn = 0
    for s, y in zip(scores, labels):
        p = 1 if s >= threshold else 0
        if p and y: tp += 1
        elif p and not y: fp += 1
        elif not p and not y: tn += 1
        else: fn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}

def metrics(scores, labels, threshold=0.5):
    c = confusion(scores, labels, threshold)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    n = max(tp + fp + tn + fn, 1)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return {"accuracy": (tp + tn) / n, "precision": prec, "recall_sensitivity": rec,
            "specificity": spec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "fnr": fn / (fn + tp) if fn + tp else 0.0,
            "roc_auc": roc_auc(scores, labels), "pr_auc": pr_auc(scores, labels),
            "eer": eer(scores, labels), "brier": brier(scores, labels),
            "ece": ece(scores, labels), "confusion": c, "samples": n,
            "threshold": threshold}

def roc_auc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return wins / (len(pos) * len(neg))

def pr_auc(scores, labels):
    order = sorted(zip(scores, labels), reverse=True)
    total_pos = sum(labels)
    if not total_pos:
        return None
    tp = fp = 0; prev_r = 0.0; area = 0.0
    for _, y in order:
        if y: tp += 1
        else: fp += 1
        r = tp / total_pos; p = tp / (tp + fp)
        area += p * (r - prev_r); prev_r = r
    return area

def eer(scores, labels):
    best, best_t = 1.0, 0.5
    for i in range(101):
        t = i / 100
        c = confusion(scores, labels, t)
        fpr = c["fp"] / (c["fp"] + c["tn"]) if c["fp"] + c["tn"] else 0
        fnr = c["fn"] / (c["fn"] + c["tp"]) if c["fn"] + c["tp"] else 0
        if abs(fpr - fnr) < best:
            best, best_t = abs(fpr - fnr), (fpr + fnr) / 2
    return best_t

def brier(scores, labels):
    return sum((s - y) ** 2 for s, y in zip(scores, labels)) / max(len(scores), 1)

def ece(scores, labels, bins=10):
    total = 0.0
    for b in range(bins):
        idx = [i for i, s in enumerate(scores) if b / bins <= s < (b + 1) / bins or (b == bins - 1 and s == 1.0)]
        if idx:
            conf = sum(scores[i] for i in idx) / len(idx)
            acc = sum(labels[i] for i in idx) / len(idx)
            total += len(idx) / len(scores) * abs(conf - acc)
    return total

def bootstrap_ci(scores, labels, metric="roc_auc", seed=42, rounds=200):
    rng = random.Random(seed); vals = []
    n = len(scores)
    for _ in range(rounds):
        idx = [rng.randrange(n) for _ in range(n)]
        s = [scores[i] for i in idx]; y = [labels[i] for i in idx]
        if len(set(y)) < 2:
            continue
        v = metrics(s, y)[metric]
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return {"metric": metric, "low": vals[int(0.025 * len(vals))],
            "high": vals[min(len(vals) - 1, int(0.975 * len(vals)))]}
