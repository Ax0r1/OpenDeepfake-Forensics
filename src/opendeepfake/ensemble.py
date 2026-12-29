"""Ensemble + test-time augmentation (TTA) score combination.

Pure, deterministic, dependency-free. Combines per-model / per-view
manipulation scores in [0,1]. Missing models are excluded, never
treated as 0. Weights are validated and renormalised over available
members only. No score is fabricated: empty input raises.
"""
from __future__ import annotations
import math

def _check(scores):
    vals=[float(s) for s in scores if s is not None]
    if not vals: raise ValueError("no available scores to ensemble")
    if any(not (0.0<=v<=1.0) or math.isnan(v) for v in vals):
        raise ValueError("scores must be in [0,1]")
    return vals

def ensemble_mean(scores, weights=None):
    vals=_check(scores)
    if weights is None: return sum(vals)/len(vals)
    pairs=[(float(s),float(w)) for s,w in zip(scores,weights) if s is not None]
    if any(w<0 for _,w in pairs): raise ValueError("weights must be >= 0")
    tot=sum(w for _,w in pairs)
    if tot<=0: raise ValueError("weights must sum to > 0")
    return sum(s*w for s,w in pairs)/tot

def ensemble_median(scores):
    vals=sorted(_check(scores)); n=len(vals)
    return vals[n//2] if n%2 else (vals[n//2-1]+vals[n//2])/2

def ensemble_trimmed_mean(scores, trim=0.25):
    vals=sorted(_check(scores))
    k=int(len(vals)*trim)
    core=vals[k:len(vals)-k] if len(vals)-2*k>0 else vals
    return sum(core)/len(core)

def logit_average(scores, eps=1e-6):
    """Average in logit space (geometric odds); sharper than mean."""
    vals=_check(scores)
    logits=[math.log(min(max(v,eps),1-eps)/(1-min(max(v,eps),1-eps))) for v in vals]
    m=sum(logits)/len(logits)
    return 1/(1+math.exp(-m))

def tta_combine(view_scores, method="trimmed_mean"):
    """Combine TTA views (flip/crop/jpeg-recompressed/...)."""
    fn={"mean":ensemble_mean,"median":ensemble_median,
        "trimmed_mean":ensemble_trimmed_mean,"logit":logit_average}.get(method)
    if fn is None: raise ValueError(f"unknown TTA method {method}")
    vals=_check(view_scores)
    return {"score":fn(vals),"views":len(vals),"method":method,
            "spread":max(vals)-min(vals),
            "note":"TTA spread is an uncertainty indicator, not proof."}

def ensemble_report(member_scores, weights=None, method="mean"):
    """member_scores: {name: score|None}. Returns traceable report."""
    avail={k:v for k,v in member_scores.items() if v is not None}
    missing=[k for k,v in member_scores.items() if v is None]
    if not avail: raise ValueError("all ensemble members unavailable")
    w=None
    if weights: w=[weights.get(k,1.0) for k in avail]
    if method=="mean": score=ensemble_mean(list(avail.values()),w)
    elif method=="median": score=ensemble_median(list(avail.values()))
    elif method=="logit": score=logit_average(list(avail.values()))
    else: raise ValueError(f"unknown ensemble method {method}")
    return {"score":score,"method":method,"members_used":sorted(avail),
            "members_missing":missing,
            "member_scores":dict(avail),
            "disagreement":max(avail.values())-min(avail.values())}
