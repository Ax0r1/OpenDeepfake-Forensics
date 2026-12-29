"""Competitor comparison harness: fair, same-manifest evaluation.

Every system (ours or a competitor) is scored on the IDENTICAL sample
ids with identical labels. Input: {system_name: {sample_id: score}}
plus labels {sample_id: 0/1}. A system missing samples is reported
with its coverage; metrics use only its covered samples and the
report flags incomplete coverage instead of silently comparing
different subsets. Paired bootstrap on the shared subset estimates
the AUC difference CI. No competitor result is ever invented here:
scores must be supplied by the operator from real runs.
"""
from __future__ import annotations
import random
from .evaluation import metrics, roc_auc

def compare_systems(system_scores, labels, threshold=0.5, seed=42, rounds=500):
    ids=sorted(labels)
    if len(set(labels.values()))<2: raise ValueError("labels need both classes")
    systems={}
    for name,scores in system_scores.items():
        covered=[i for i in ids if scores.get(i) is not None]
        entry={"coverage":len(covered)/len(ids),"samples":len(covered),
               "complete":len(covered)==len(ids)}
        if covered and len(set(labels[i] for i in covered))==2:
            entry["metrics"]=metrics([float(scores[i]) for i in covered],
                                      [labels[i] for i in covered],threshold)
        else:
            entry["metrics"]=None
            entry["note"]="insufficient covered samples for metrics"
        systems[name]=entry
    # paired AUC-difference CI for every pair on shared covered ids
    names=sorted(system_scores); pairs={}
    rng=random.Random(seed)
    for a in range(len(names)):
        for b in range(a+1,len(names)):
            na,nb=names[a],names[b]
            shared=[i for i in ids if system_scores[na].get(i) is not None
                    and system_scores[nb].get(i) is not None]
            if len(shared)<10 or len(set(labels[i] for i in shared))<2:
                pairs[f"{na} vs {nb}"]={"status":"NOT_RUN",
                    "reason":"fewer than 10 shared labelled samples"}; continue
            diffs=[]
            for _ in range(rounds):
                sample=[shared[rng.randrange(len(shared))] for _ in shared]
                y=[labels[i] for i in sample]
                if len(set(y))<2: continue
                aa=roc_auc([float(system_scores[na][i]) for i in sample],y)
                bb=roc_auc([float(system_scores[nb][i]) for i in sample],y)
                if aa is not None and bb is not None: diffs.append(aa-bb)
            diffs.sort()
            pairs[f"{na} vs {nb}"]={
                "shared_samples":len(shared),
                "auc_a":roc_auc([float(system_scores[na][i]) for i in shared],
                                [labels[i] for i in shared]),
                "auc_b":roc_auc([float(system_scores[nb][i]) for i in shared],
                                [labels[i] for i in shared]),
                "auc_diff_ci95":[diffs[int(0.025*len(diffs))],
                                 diffs[min(len(diffs)-1,int(0.975*len(diffs)))]] if diffs else None,
                "note":"CI excluding 0 supports a difference on THIS set only."}
    return {"samples":len(ids),"threshold":threshold,"systems":systems,
            "pairwise":pairs,
            "fairness":"identical ids/labels for every system; coverage flagged",
            "warning":"Comparison is valid only for the supplied scores and set."}

def load_score_file(path):
    """CSV id,score or JSON {id:score} / [{id,score}]."""
    import csv, json
    from pathlib import Path
    p=Path(path)
    if p.suffix.lower()==".json":
        data=json.loads(p.read_text())
        if isinstance(data,dict): return {str(k):float(v) for k,v in data.items()}
        return {str(r["id"]):float(r["score"]) for r in data}
    with open(p,newline="",encoding="utf-8") as f:
        return {str(r["id"]):float(r["score"]) for r in csv.DictReader(f)}
