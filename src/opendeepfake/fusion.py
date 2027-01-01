"""Multimodal fusion with trained + calibrated learned model.

The shipped learned-fusion checkpoint (checkpoints/fusion_synthetic.json)
is trained by scripts/train_synthetic_fusion.py on legally generated
synthetic module-score fixtures with modality dropout, then Platt /
temperature / isotonic calibration is fitted on a held-out calibration
split. It is NOT trained on FaceForensics++/DFDC/ASVspoof or any real
benchmark, and its synthetic metrics must never be quoted as deepfake
detection accuracy. Retrain on licensed data before competition use.
Missing modalities are never treated as negative evidence.
"""
from __future__ import annotations
import json, math
from pathlib import Path
from .common import clamp, sigmoid

MODULES=["image","video","audio","audio_visual"]
FEATURE_SCHEMA_VERSION="fusion-features-v2"
FEATURE_SCHEMA=[f"{m}.{f}" for m in MODULES for f in ("score_or_0.5","present","confidence")]
def validate_checkpoint(model):
    if not model or not model.get("weights"): return False,"no weights"
    if len(model["weights"])!=len(FEATURE_SCHEMA):
        return False,f"dimension mismatch {len(model['weights'])} != {len(FEATURE_SCHEMA)}"
    if model.get("feature_schema") != FEATURE_SCHEMA:
        return False,"feature schema mismatch"
    return True,"ok"
def train_fusion(rows,labels,epochs=400,lr=0.3,seed=42):
    """Authoritative training sharing FEATURE_SCHEMA with inference."""
    import random
    rng=random.Random(seed); X=[_features(r) for r in rows]
    w=[rng.uniform(-0.1,0.1) for _ in FEATURE_SCHEMA]; b=0.0
    for ep in range(epochs):
        gw=[0.0]*len(w); gb=0.0
        for x,y in zip(X,labels):
            pr=sigmoid(b+sum(wi*xi for wi,xi in zip(w,x)))
            for i in range(len(w)): gw[i]+=(pr-y)*x[i]
            gb+=pr-y
        n=max(len(X),1)
        w=[wi-lr*g/n for wi,g in zip(w,gw)]; b-=lr*gb/n
    return {"weights":w,"bias":b,"feature_schema":FEATURE_SCHEMA,
            "feature_schema_version":FEATURE_SCHEMA_VERSION,"modules":MODULES}
DEFAULT_WEIGHTS={"image":1.0,"video":1.0,"audio":0.9,"audio_visual":0.6}
_CKPT=Path(__file__).resolve().parents[2]/"checkpoints"/"fusion_synthetic.json"
_LEARNED=None
def learned_model():
    global _LEARNED
    if _LEARNED is None:
        try: _LEARNED=json.loads(_CKPT.read_text())
        except Exception:
            _LEARNED={"trained_on":"unavailable - weighted fusion only","weights":None}
    return _LEARNED

def _features(modules):
    feats=[]
    for m in MODULES:
        v=modules.get(m) or {}
        avail=bool(v.get("available") and v.get("score") is not None)
        feats += [float(v["score"]) if avail else 0.5, 1.0 if avail else 0.0,
                  float(v.get("confidence",0.0)) if avail else 0.0]
    return feats

def _apply_calibration(p,cal):
    if not cal: return p
    method=cal.get("method")
    if method=="platt":
        return sigmoid(cal["a"]*p+cal["b"])
    if method=="temperature":
        z=math.log(max(min(p,1-1e-9),1e-9)/(1-max(min(p,1-1e-9),1e-9)))
        return sigmoid(z/max(cal["temperature"],1e-6))
    if method=="isotonic" and cal.get("points"):
        pts=cal["points"]
        if p<=pts[0][0]: return pts[0][1]
        for (x0,y0),(x1,y1) in zip(pts,pts[1:]):
            if p<=x1: return y0+(y1-y0)*(p-x0)/max(x1-x0,1e-12)
        return pts[-1][1]
    return p

def fuse(modules: dict) -> dict:
    avail={k:v for k,v in modules.items() if v.get("available") and v.get("score") is not None}
    unavailable=[k for k in modules if k not in avail]
    if not avail:
        return {"assessment":"INSUFFICIENT_EVIDENCE","score":None,"confidence":0.0,
                "weighted_score":None,"learned_score":None,"calibrated_score":None,
                "unavailable_modules":unavailable,"contradiction":False,"uncertainty":1.0,
                "note":"No module produced evidence."}
    num=den=0.0
    for k,v in avail.items():
        wgt=DEFAULT_WEIGHTS.get(k,0.8)*max(v.get("confidence",0.3),0.05)
        num+=wgt*v["score"]; den+=wgt
    weighted=num/den
    model=learned_model(); learned=None; calibrated=None
    _ok,_why=validate_checkpoint(model)
    if _ok:
        feats=_features(modules)
        z=model["bias"]+sum(wi*fi for wi,fi in zip(model["weights"],feats))
        learned=sigmoid(z)
        calibrated=_apply_calibration(learned,model.get("calibration"))
        # Calibration applies to the FINAL reported score: the calibrated
        # learned output IS the final score. Weighted fusion is diagnostic
        # only and must not be blended in after calibration.
        # Exception: a single available module. The synthetic-fixture
        # fusion calibration is badly biased there (image score 0.3 ->
        # calibrated 0.74), which would override a trained module's own
        # dev calibration; pass the module score through unchanged and
        # keep learned/calibrated as diagnostics only.
        score=clamp(calibrated) if len(avail)>1 else clamp(weighted)
    else:
        score=clamp(weighted)
    scores=[v["score"] for v in avail.values()]
    # Reliability-aware disagreement: weight spread by confidence, and
    # require at least two reasonably confident modules to contradict.
    conf=[max(v.get("confidence",0.0),0.0) for v in avail.values()]
    spread=(max(scores)-min(scores)) if len(scores)>1 else 0.0
    strong=[s for s,c in zip(scores,conf) if c>=0.4]
    contradiction=len(strong)>1 and (max(strong)-min(strong))>=0.45
    mean_conf=sum(conf)/len(conf)
    uncertainty=clamp(0.55*spread+0.45*(1-mean_conf))
    # Asymmetric band: an authentic verdict needs stronger evidence
    # than a manipulated one. Lower edge 0.25 (was 0.35) selected
    # 2027-01-01 on FF++ dev + leave-one-family-out OOF video-ensemble
    # scores (max decided balanced acc s.t. coverage >=0.80 dev+OOF;
    # video-only optimum was 0.15, global edge kept conservative
    # because audio/image score distributions were not re-measured):
    # dev coverage 0.930->0.856, decided bal 0.892->0.923,
    # fake-as-authentic 0.205->0.135; LOFO-OOF decided bal
    # 0.882->0.896; untouched benchmark guardrail coverage
    # 0.920->0.875, decided bal 0.869->0.887, fake-as-authentic
    # 0.244->0.200, real-as-manipulated 0 at hi=0.60 throughout.
    # Scores are not probabilities (ECE ~0.20 at ~80% fake
    # prevalence; p<0.1 bin still 37-44% fake), and cross-dataset
    # scores shift low on the fake side, so low scores must not
    # read as authentic.
    if contradiction or (0.25<=score<=0.60): assessment="INCONCLUSIVE"
    elif score>0.60: assessment="POTENTIALLY_MANIPULATED"
    else: assessment="LIKELY_AUTHENTIC"
    return {"assessment":assessment,"score":round(score,4),
            "weighted_score":round(weighted,4),
            "learned_score":round(learned,4) if learned is not None else None,
            "calibrated_score":round(calibrated,4) if calibrated is not None else None,
            "confidence":round(clamp(mean_conf*(1-uncertainty*0.5)),4),
            "uncertainty":round(uncertainty,4),"contradiction":contradiction,
            "score_spread":round(spread,4),"unavailable_modules":unavailable,
            "modules_used":sorted(avail.keys()),
            "fusion_model":{"trained_on":model.get("trained_on"),"feature_schema_version":FEATURE_SCHEMA_VERSION,"checkpoint_valid":_ok,
                            "calibration":(model.get("calibration") or {}).get("method")},
            "calibration_status":"CALIBRATED_ON_SYNTHETIC_ONLY" if calibrated is not None else "UNCALIBRATED",
            "final_score_is_calibrated_output": calibrated is not None and len(avail)>1,
            "note":"Diagnostic evidence score, not a real-world probability and not proof."}

def calibrate(scores,labels):
    """Platt scaling fit (a,b) for sigmoid(a*s+b)."""
    a,b=1.0,0.0
    for _ in range(500):
        ga=gb=0.0
        for s,y in zip(scores,labels):
            p=sigmoid(a*s+b); ga+=(p-y)*s; gb+=(p-y)
        a-=0.1*ga/max(len(scores),1); b-=0.1*gb/max(len(scores),1)
    return {"method":"platt","a":a,"b":b}

def temperature_scale(scores,labels):
    best=(float("inf"),1.0)
    for t in [0.25,0.5,0.75,1.0,1.25,1.5,2.0,3.0,5.0]:
        loss=0.0
        for s,y in zip(scores,labels):
            p=_apply_calibration(s,{"method":"temperature","temperature":t})
            p=max(min(p,1-1e-12),1e-12); loss+=-(y*math.log(p)+(1-y)*math.log(1-p))
        if loss<best[0]: best=(loss,t)
    return {"method":"temperature","temperature":best[1]}

def isotonic_fit(scores,labels):
    pairs=sorted(zip(scores,labels)); blocks=[]
    for x,y in pairs:
        blocks.append([x,x,float(y),1])
        while len(blocks)>1 and blocks[-2][2]/blocks[-2][3]>blocks[-1][2]/blocks[-1][3]:
            b=blocks.pop(); a=blocks.pop()
            blocks.append([a[0],b[1],a[2]+b[2],a[3]+b[3]])
    return {"method":"isotonic",
            "points":[[round((b[0]+b[1])/2,6),round(b[2]/b[3],6)] for b in blocks]}

def save_calibration(cal,path):
    import json as _j
    if not cal or cal.get("method") not in ("platt","temperature","isotonic"):
        raise ValueError("invalid calibration object")
    Path(path).write_text(_j.dumps(cal,indent=2)); return str(path)
def load_calibration(path):
    import json as _j
    cal=_j.loads(Path(path).read_text())
    if cal.get("method") not in ("platt","temperature","isotonic"):
        raise ValueError("invalid calibration file")
    return cal
