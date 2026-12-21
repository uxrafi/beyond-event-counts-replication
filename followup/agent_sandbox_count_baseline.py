"""Fit a count-only logistic baseline on validated synthetic training views."""
from __future__ import annotations
import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction import DictVectorizer
if __package__:
    from .replication_utils import ROOT, sha256, dump
    from .agent_sandbox_evaluate import read_jsonl, choose_thresholds, evaluate_test, pair_ranking, decision
else:
    from replication_utils import ROOT, sha256, dump
    from agent_sandbox_evaluate import read_jsonl, choose_thresholds, evaluate_test, pair_ranking, decision

def join_views(inputs,labels):
    index={r["view_id"]:r for r in inputs}
    if len(index)!=len(inputs) or len({r["view_id"] for r in labels})!=len(labels) or set(index)!={r["view_id"] for r in labels}:
        raise ValueError("input/label IDs must be unique and identical")
    # Only visible tokens enter features: identifiers/labels are not features.
    if any(set(r)!={"view_id","tokens"} for r in inputs):
        raise ValueError("unexpected model input fields")
    return [dict(Counter(index[r["view_id"]]["tokens"])) for r in labels],np.array([r["label"] for r in labels],dtype=int)

def fit(data):
    manifest=json.loads((data/"manifest.json").read_text())
    frozen=json.loads((ROOT/"results/verification/agent_sandbox_pilot_v1.json").read_text())
    if manifest!=frozen: raise ValueError("pilot manifest not frozen version")
    for name,digest in manifest["sha256"].items():
        if sha256(data/name)!=digest: raise ValueError(f"digest mismatch {name}")
    tr=read_jsonl(data/"train_labels.jsonl")
    tra,y=join_views(read_jsonl(data/"train_inputs.jsonl"),tr)
    vec=DictVectorizer(sparse=True,sort=True)
    x=vec.fit_transform(tra)
    # C=1 fixed a priori; balanced pairs make hyperparameter tuning pointless.
    model=LogisticRegression(C=1.0,solver="lbfgs",max_iter=1000)
    model.fit(x,y)
    val=read_jsonl(data/"val_labels.jsonl")
    va,yv=join_views(read_jsonl(data/"val_inputs.jsonl"),val)
    vx=vec.transform(va)
    if set().union(*[set(d) for d in va])-set(vec.feature_names_): raise ValueError("unknown validation token")
    vs=model.predict_proba(vx)[:,1]
    th=choose_thresholds(val,vs)
    if th is None: raise ValueError("no feasible validation point; report without test decisions")
    test=read_jsonl(data/"test_labels.jsonl")
    te,yt=join_views(read_jsonl(data/"test_inputs.jsonl"),test)
    if set().union(*[set(d) for d in te])-set(vec.feature_names_): raise ValueError("unknown test token")
    ts=model.predict_proba(vec.transform(te))[:,1]
    templates=[{r["template_id"] for r in rows} for rows in (tr,val,test)]
    if any(a&b for i,a in enumerate(templates) for b in templates[i+1:]): raise ValueError("template overlap")
    report=evaluate_test(test,ts,th)
    if report["all"]["paired"]["ties"]!=report["all"]["paired"]["pairs"]:
        raise AssertionError("count model did not tie all pairs")
    return {"scope":"balanced synthetic task, count-only logistic regression, not real telemetry",
            "input_sha256":manifest["sha256"],"versions":{k:version(k) for k in ("numpy","scikit-learn","scipy")},
            "model":{"C":1.0,"solver":"lbfgs","features":vec.feature_names_,"coefficient":model.coef_.ravel().tolist(),"intercept":model.intercept_.tolist(),
                     "iterations":model.n_iter_.tolist()},
            "splits":{"train":{"views":len(tr),"positive":int(y.sum()),"templates":len(templates[0])},
                      "val":{"views":len(val),"positive":int(yv.sum()),"templates":len(templates[1])},
                      "test":{"views":len(test),"positive":int(yt.sum()),"templates":len(templates[2])}},
            "score_range":{"validation":[float(vs.min()),float(vs.max())],"test":[float(ts.min()),float(ts.max())]},
            "thresholds":th,"test":report}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"results/agent_sandbox_pilot_v1")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): p.error("output already exists")
    result=fit(a.data); dump(a.out,result)
    print(result["thresholds"],flush=True)
    print(result["test"]["all"],flush=True)

if __name__=="__main__": main()
