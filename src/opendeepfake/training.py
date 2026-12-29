"""Training pipelines: learned fusion + feature-classifier training with
config, seeds, early stopping, checkpoint export and model-card generation.
Deep-network fine-tuning uses the same config contract with PyTorch when
installed (see docs/models/training.md); it is not faked here."""
from __future__ import annotations
import json, random
from pathlib import Path
from .common import sigmoid
from .evaluation import metrics

def train_logistic(X, y, X_val=None, y_val=None, epochs=300, lr=0.1, l2=1e-4,
                   seed=42, patience=30):
    rng = random.Random(seed)
    d = len(X[0]) if X else 0
    w = [rng.uniform(-0.01, 0.01) for _ in range(d)]; b = 0.0
    best = (float("inf"), list(w), b); stale = 0; history = []
    for epoch in range(epochs):
        gw = [0.0] * d; gb = 0.0; loss = 0.0
        for xi, yi in zip(X, y):
            p = sigmoid(sum(wi * v for wi, v in zip(w, xi)) + b)
            loss += -(yi * _log(p) + (1 - yi) * _log(1 - p))
            for j in range(d):
                gw[j] += (p - yi) * xi[j]
            gb += p - yi
        n = max(len(X), 1)
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j])
        b -= lr * gb / n
        val_loss = loss / n
        if X_val:
            val_loss = sum(-(yi * _log(_p(w, b, xi)) + (1 - yi) * _log(1 - _p(w, b, xi)))
                           for xi, yi in zip(X_val, y_val)) / max(len(X_val), 1)
        history.append({"epoch": epoch, "loss": round(val_loss, 6)})
        if val_loss < best[0] - 1e-6:
            best = (val_loss, list(w), b); stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    return {"weights": best[1], "bias": best[2], "history": history,
            "epochs_run": len(history), "seed": seed}

def _log(p):
    import math
    return math.log(max(min(p, 1 - 1e-12), 1e-12))

def _p(w, b, x):
    return sigmoid(sum(wi * v for wi, v in zip(w, x)) + b)

def predict(model, X):
    return [_p(model["weights"], model["bias"], x) for x in X]

def train_fusion(module_score_rows, labels, out_dir, config=None, seed=42):
    """Canonical-schema fusion training (12 features, fusion.FEATURE_SCHEMA).

    Rows may be module dicts {module:{available,score,confidence}} or plain
    {module:score}. Independent train/calibration/test splits (60/20/20,
    seeded shuffle); calibration fitted ONLY on calibration split and
    evaluated on test split. Synthetic rows = software test only.
    """
    import hashlib, time
    from .fusion import FEATURE_SCHEMA, FEATURE_SCHEMA_VERSION, MODULES, _features, _apply_calibration, calibrate, temperature_scale, isotonic_fit, validate_checkpoint
    from .evaluation import brier, ece, reliability_diagram
    rows=[]
    for row in module_score_rows:
        norm={}
        for m in MODULES:
            v=row.get(m)
            if isinstance(v,dict): norm[m]=v
            elif v is not None: norm[m]={"available":True,"score":float(v),"confidence":0.7}
        rows.append(norm)
    idx=list(range(len(rows))); random.Random(seed).shuffle(idx)
    n=len(idx); a,b=int(n*0.6),int(n*0.8)
    tr,ca,te=idx[:a],idx[a:b],idx[b:]
    if not tr or not ca: raise ValueError("need enough rows for train+calibration splits")
    X=[_features(rows[i]) for i in tr]; y=[labels[i] for i in tr]
    model=train_logistic(X,y,epochs=(config or {}).get("epochs",300),seed=seed)
    ckpt={"weights":model["weights"],"bias":model["bias"],"feature_schema":FEATURE_SCHEMA,
          "feature_schema_version":FEATURE_SCHEMA_VERSION,"modules":MODULES,"seed":seed,
          "trained_on":"operator-supplied rows (see manifest); synthetic rows are software-test only"}
    ok,why=validate_checkpoint(ckpt)
    if not ok: raise ValueError(f"fusion checkpoint invalid: {why}")
    def raw(i):
        f=_features(rows[i]); return sigmoid(ckpt["bias"]+sum(w*v for w,v in zip(ckpt["weights"],f)))
    cal_scores=[raw(i) for i in ca]; cal_y=[labels[i] for i in ca]
    cands={"platt":calibrate(cal_scores,cal_y),"temperature":temperature_scale(cal_scores,cal_y),
           "isotonic":isotonic_fit(cal_scores,cal_y)}
    scored={k:brier([_apply_calibration(s,c) for s in cal_scores],cal_y) for k,c in cands.items()}
    best=min(scored,key=scored.get); ckpt["calibration"]=cands[best]
    ckpt["calibration_report"]={"method":best,"split":"independent calibration split",
        "calibration_samples":len(ca),"candidate_brier":scored,
        "brier":scored[best],"ece":ece([_apply_calibration(s,cands[best]) for s in cal_scores],cal_y),
        "reliability_diagram":reliability_diagram([_apply_calibration(s,cands[best]) for s in cal_scores],cal_y)}
    test_metrics=None
    if te:
        ts=[_apply_calibration(raw(i),ckpt["calibration"]) for i in te]
        test_metrics=metrics(ts,[labels[i] for i in te])
    ckpt["checkpoint_sha256"]=hashlib.sha256(json.dumps(
        {k:ckpt[k] for k in ("weights","bias","feature_schema")},sort_keys=True).encode()).hexdigest()
    result={"model":ckpt,"modules":MODULES,"feature_schema":FEATURE_SCHEMA,
            "splits":{"train":len(tr),"calibration":len(ca),"test":len(te)},
            "test_metrics":test_metrics,"trained_at_unix":time.time(),"seed":seed}
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    (out/"fusion_checkpoint.json").write_text(json.dumps(result,indent=2,default=str))
    (out/"MODEL_CARD.md").write_text("# Learned Fusion Model Card\n\nCanonical schema "
        f"{FEATURE_SCHEMA_VERSION} (12 features). Calibration on independent split. "
        "Synthetic data is software-test only, never scientific evidence.\n")
    return result

def train_torch_classifier(model, train_loader, val_loader=None, epochs=5, lr=1e-4,
    device="auto", grad_accum=1, mixed_precision=True, patience=3,
    checkpoint_path=None, resume_from=None, seed=42, freeze_backbone=False):
    """Real PyTorch fine-tuning loop (transfer learning). Requires torch +
    operator data; NOT VERIFIED where torch/GPU/dataset unavailable.
    Supports AMP, gradient accumulation, early stopping, resume, best
    checkpoint by validation loss. Multi-GPU via torchrun/DDP wrapping by caller."""
    try:
        import torch
    except ImportError as e:
        raise RuntimeError("PyTorch not installed; deep training NOT RUN") from e
    from .hardware import select_device
    torch.manual_seed(seed)
    dev=select_device(device)
    if freeze_backbone and hasattr(model,"backbone"):
        for prm in model.backbone.parameters(): prm.requires_grad=False
    model=model.to(dev)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=max(epochs,1))
    scaler=torch.amp.GradScaler("cuda",enabled=mixed_precision and dev.startswith("cuda"))
    start=0; best=float("inf"); stale=0; history=[]
    if resume_from:
        st=torch.load(resume_from,map_location=dev,weights_only=False)  # nosec B614 - operator-supplied own checkpoint only
        model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"]); start=st.get("epoch",0)
        if st.get("scheduler"): sched.load_state_dict(st["scheduler"])
        if st.get("scaler"):
            try: scaler.load_state_dict(st["scaler"])
            except Exception: pass
        best=st.get("best_loss",float("inf"))
    for epoch in range(start,epochs):
        model.train(); opt.zero_grad(); tot=0.0; steps=0
        for i,(x,y) in enumerate(train_loader):
            x,y=x.to(dev),y.to(dev)
            with torch.amp.autocast("cuda",enabled=mixed_precision and dev.startswith("cuda")):
                loss=torch.nn.functional.cross_entropy(model(x),y)/grad_accum
            scaler.scale(loss).backward(); tot+=float(loss)*grad_accum; steps+=1
            if (i+1)%grad_accum==0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
        if steps % grad_accum:  # flush incomplete final accumulation batch
            scaler.step(opt); scaler.update(); opt.zero_grad()
        sched.step()
        val=None
        if val_loader is not None:
            model.eval(); vl=0.0; vs=0
            with torch.no_grad():
                for x,y in val_loader:
                    vl+=float(torch.nn.functional.cross_entropy(model(x.to(dev)),y.to(dev))); vs+=1
            val=vl/max(vs,1)
        history.append({"epoch":epoch,"train_loss":tot/max(steps,1),"val_loss":val,"device":dev})
        score=val if val is not None else tot/max(steps,1)
        if score<best-1e-6:
            best=score; stale=0
            if checkpoint_path:
                torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),
                            "scheduler":sched.state_dict(),"scaler":scaler.state_dict(),
                            "best_loss":best,"epoch":epoch+1,"seed":seed,"device":dev},checkpoint_path)
        else:
            stale+=1
            if stale>=patience: break
    return {"history":history,"best_loss":best,"device":dev,"seed":seed,
            "checkpoint_path":checkpoint_path}
