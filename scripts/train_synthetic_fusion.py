"""Train learned fusion on legally generated synthetic fixtures.

Generates deterministic synthetic module-score rows (no external dataset,
no restricted media), trains logistic fusion with modality dropout,
fits Platt/temperature/isotonic calibration on a held-out calibration
split, evaluates on a disjoint synthetic test split, and writes
checkpoints/fusion_synthetic.json. Synthetic metrics describe only this
fixture generator - never quote them as deepfake accuracy.
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from opendeepfake.training import train_logistic, predict
from opendeepfake.evaluation import metrics
from opendeepfake.fusion import calibrate, temperature_scale, isotonic_fit, MODULES, _features, _apply_calibration

def gen(n,seed):
    rng=random.Random(seed); rows=[]; labels=[]
    for _ in range(n):
        y=rng.randint(0,1); modules={}
        for m in MODULES:
            if rng.random()<0.25: continue  # modality dropout / missing
            centre=0.72 if y else 0.28
            score=min(0.99,max(0.01,rng.gauss(centre,0.16)))
            modules[m]={"available":True,"score":score,"confidence":rng.uniform(0.4,0.95)}
        if not modules: continue
        rows.append(modules); labels.append(y)
    return rows,labels

def main():
    train_rows,y_train=gen(4000,42); cal_rows,y_cal=gen(1500,43); test_rows,y_test=gen(1500,44)
    X=[_features(r) for r in train_rows]
    model=train_logistic(X,y_train,epochs=400,lr=0.3,seed=42)
    cal_scores=predict(model,[_features(r) for r in cal_rows])
    candidates={"platt":calibrate(cal_scores,y_cal),
                "temperature":temperature_scale(cal_scores,y_cal),
                "isotonic":isotonic_fit(cal_scores,y_cal)}
    # pick calibration by Brier on calibration split, report all
    from opendeepfake.evaluation import brier, ece
    scored={k:{"brier":brier([_apply_calibration(s,c) for s in cal_scores],y_cal),
               "ece":ece([_apply_calibration(s,c) for s in cal_scores],y_cal)}
            for k,c in candidates.items()}
    best=min(scored,key=lambda k:scored[k]["brier"])
    test_scores=[_apply_calibration(s,candidates[best])
                 for s in predict(model,[_features(r) for r in test_rows])]
    out={"weights":model["weights"],"bias":model["bias"],"modules":MODULES,
         "features":"per module [score_or_0.5, present_flag, confidence]",
         "calibration":candidates[best],"calibration_candidates":scored,
         "trained_on":"synthetic module-score fixtures generated in-repo (seed 42); "
                      "NOT a real deepfake dataset - no benchmark claim",
         "splits":{"train":len(y_train),"calibration":len(y_cal),"test":len(y_test)},
         "synthetic_test_metrics":metrics(test_scores,y_test)}
    dest=Path(__file__).resolve().parents[1]/"checkpoints"/"fusion_synthetic.json"
    dest.write_text(json.dumps(out,indent=2))
    print(json.dumps({"checkpoint":str(dest),"calibration":best,
                      "synthetic_test_accuracy":out["synthetic_test_metrics"]["accuracy"],
                      "synthetic_test_ece":out["synthetic_test_metrics"]["ece"]},indent=2))

if __name__=="__main__": main()
