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
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "far": fp / (fp + tn) if fp + tn else 0.0, "frr": fn / (fn + tp) if fn + tp else 0.0,
            "fnr": fn / (fn + tp) if fn + tp else 0.0,
            "roc_auc": roc_auc(scores, labels), "pr_auc": pr_auc(scores, labels),
            "eer": eer(scores, labels), "balanced_accuracy": balanced_accuracy(scores, labels, threshold), "mcc": mcc(scores, labels, threshold), "average_precision": average_precision(scores, labels), "tpr_at_fpr_1pct": tpr_at_fpr(scores, labels, 0.01), "brier": brier(scores, labels),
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
    """Step-wise average precision with tied scores grouped at one
    threshold (sorting ties by label would inflate AP)."""
    total_pos = sum(labels)
    if not total_pos:
        return None
    tp = fp = 0; prev_r = 0.0; area = 0.0
    for t in sorted(set(scores), reverse=True):
        group = [y for s, y in zip(scores, labels) if s == t]
        tp += sum(group); fp += len(group) - sum(group)
        r = tp / total_pos; p = tp / (tp + fp)
        area += p * (r - prev_r); prev_r = r
    return area

def eer(scores, labels):
    """Authoritative EER: interpolated FAR=FRR crossing on DET points.
    Returns the error rate, never a threshold (see eer_with_threshold)."""
    if len(set(labels))<2: return None
    pts=det_curve(scores,labels)
    # Sentinels just outside the observed score range (scores are not
    # always probabilities: e.g. the raw one-class audio score is > 1).
    lo, hi = min(scores), max(scores)
    pts=[{"threshold":lo-1e-9,"fpr":1.0,"fnr":0.0}]+pts+[{"threshold":hi+1e-9,"fpr":0.0,"fnr":1.0}]
    pts=sorted(pts,key=lambda d:d["threshold"])
    for a,b in zip(pts,pts[1:]):
        da=a["fpr"]-a["fnr"]; db=b["fpr"]-b["fnr"]
        if da==0: return a["fpr"]
        if da*db<0:
            frac=da/(da-db)
            return a["fpr"]+frac*(b["fpr"]-a["fpr"])
    return min(pts,key=lambda d:abs(d["fpr"]-d["fnr"]))["fpr"] if pts else None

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

# --- competition-grade additions (correct definitions) ---
def balanced_accuracy(scores, labels, threshold=0.5):
    c = confusion(scores, labels, threshold)
    tpr = c["tp"]/(c["tp"]+c["fn"]) if c["tp"]+c["fn"] else 0.0
    tnr = c["tn"]/(c["tn"]+c["fp"]) if c["tn"]+c["fp"] else 0.0
    return (tpr+tnr)/2

def mcc(scores, labels, threshold=0.5):
    c = confusion(scores, labels, threshold)
    den = math.sqrt((c["tp"]+c["fp"])*(c["tp"]+c["fn"])*(c["tn"]+c["fp"])*(c["tn"]+c["fn"]))
    return ((c["tp"]*c["tn"]-c["fp"]*c["fn"])/den) if den else 0.0

def average_precision(scores, labels):
    """Step-wise AP (area under PR step curve). pr_auc above is this AP;
    it is NOT trapezoidal PR-AUC - named correctly here."""
    return pr_auc(scores, labels)

def tpr_at_fpr(scores, labels, max_fpr=0.01):
    best = 0.0
    for t in sorted(set(scores), reverse=True):
        c = confusion(scores, labels, t)
        fpr = c["fp"]/(c["fp"]+c["tn"]) if c["fp"]+c["tn"] else 0.0
        tpr = c["tp"]/(c["tp"]+c["fn"]) if c["tp"]+c["fn"] else 0.0
        if fpr <= max_fpr:
            best = max(best, tpr)
    return best

def det_curve(scores, labels):
    pts = []
    for t in sorted(set(scores)):
        c = confusion(scores, labels, t)
        pts.append({"threshold": t,
                    "fpr": c["fp"]/(c["fp"]+c["tn"]) if c["fp"]+c["tn"] else 0.0,
                    "fnr": c["fn"]/(c["fn"]+c["tp"]) if c["fn"]+c["tp"] else 0.0})
    return pts

def eer_with_threshold(scores, labels):
    best = (1.0, 0.5, 0.0)
    for t in sorted(set([0.0]+list(scores)+[1.0])):
        c = confusion(scores, labels, t)
        fpr = c["fp"]/(c["fp"]+c["tn"]) if c["fp"]+c["tn"] else 0.0
        fnr = c["fn"]/(c["fn"]+c["tp"]) if c["fn"]+c["tp"] else 0.0
        if abs(fpr-fnr) < best[0]:
            best = (abs(fpr-fnr), t, (fpr+fnr)/2)
    return {"eer": best[2], "threshold": best[1]}

def min_dcf(scores, labels, p_target=0.01, c_miss=1.0, c_fa=1.0):
    """Minimum detection cost (ASVspoof-style, without tandem t-DCF terms)."""
    best = float("inf")
    for t in sorted(set([0.0]+list(scores)+[1.0])):
        c = confusion(scores, labels, t)
        fnr = c["fn"]/(c["fn"]+c["tp"]) if c["fn"]+c["tp"] else 0.0
        fpr = c["fp"]/(c["fp"]+c["tn"]) if c["fp"]+c["tn"] else 0.0
        best = min(best, c_miss*p_target*fnr + c_fa*(1-p_target)*fpr)
    norm = min(c_miss*p_target, c_fa*(1-p_target))
    return {"min_dcf": best, "min_dcf_normalized": best/norm if norm else None}

def reliability_diagram(scores, labels, bins=10):
    out = []
    for b in range(bins):
        idx = [i for i, s in enumerate(scores)
               if b/bins <= s < (b+1)/bins or (b == bins-1 and s == 1.0)]
        out.append({"bin": [b/bins, (b+1)/bins], "count": len(idx),
                    "mean_score": sum(scores[i] for i in idx)/len(idx) if idx else None,
                    "positive_rate": sum(labels[i] for i in idx)/len(idx) if idx else None})
    return out

def risk_coverage(scores, labels):
    order = sorted(range(len(scores)), key=lambda i: -abs(scores[i]-0.5))
    out = []
    for k in range(1, len(order)+1):
        idx = order[:k]
        err = sum(1 for i in idx if (scores[i] >= 0.5) != bool(labels[i]))/k
        out.append({"coverage": k/len(order), "risk": err})
    return out

def group_bootstrap_ci(scores, labels, groups, metric="roc_auc", seed=42, rounds=200):
    """Cluster bootstrap: resample groups, not samples (identity/source-safe)."""
    import random
    rng = random.Random(seed)
    uniq = sorted(set(groups)); vals = []
    by_group = {g: [i for i in range(len(scores)) if groups[i] == g] for g in uniq}
    for _ in range(rounds):
        idx = []
        for _ in range(len(uniq)):
            idx += by_group[rng.choice(uniq)]
        s = [scores[i] for i in idx]; y = [labels[i] for i in idx]
        if len(set(y)) < 2:
            continue
        v = metrics(s, y).get(metric)
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    vals.sort()
    return {"metric": metric, "groups": len(uniq),
            "low": vals[int(0.025*(len(vals)-1))],
            "high": vals[int(0.975*(len(vals)-1))]}
