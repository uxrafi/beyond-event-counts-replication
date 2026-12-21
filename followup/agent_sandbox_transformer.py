"""Five-seed CPU Transformer evaluation of the frozen synthetic pilot.

Architecture, epoch budget, optimizer, validation checkpoint rule and
decision rule fixed before training. No test labels read for model selection.
"""
from __future__ import annotations
import argparse
import copy
from importlib.metadata import version
import json
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.metrics import average_precision_score
if __package__:
    from .replication_utils import ROOT, sha256, dump, DEFAULT_SEEDS
    from .agent_sandbox_evaluate import read_jsonl, align, choose_thresholds, evaluate_test
    from .agent_sandbox import MASKS
else:
    from replication_utils import ROOT, sha256, dump, DEFAULT_SEEDS
    from agent_sandbox_evaluate import read_jsonl, align, choose_thresholds, evaluate_test
    from agent_sandbox import MASKS
sys.path.insert(0, str(ROOT))
from independent_hdfs.models import TraceTransformer, ModelConfig

CONFIG = {
    "d_model":32, "nhead":4, "num_layers":2, "dim_feedforward":64,
    "dropout":0.1, "max_len":50, "pad_id":0,
    "padded_width":20, "batch_size":256, "epochs":20,
    "learning_rate":0.001, "weight_decay":0.01, "cpu_threads":3,
    "checkpoint_selection":"max validation AP; earliest epoch on ties",
    "seeds":list(DEFAULT_SEEDS),
}

def tokens_only(inputs):
    if any(set(r)!={"view_id","tokens"} or not isinstance(r["tokens"],list)
           or not r["tokens"] or any(not isinstance(t,str) for t in r["tokens"]) for r in inputs):
        raise ValueError("invalid visible-token input records")
    ids=[r["view_id"] for r in inputs]
    if len(set(ids))!=len(ids): raise ValueError("duplicate input identifier")
    return ids,[r["tokens"] for r in inputs]

def encode_inputs(inputs,vocab,width):
    ids,seq=tokens_only(inputs)
    x=np.zeros((len(ids),width),dtype=np.int64)
    for i,t in enumerate(seq):
        if len(t)>width or any(w not in vocab for w in t):
            raise ValueError("truncation or unknown token not allowed")
        x[i,:len(t)]=[vocab[w] for w in t]
    return ids,x

def label_vector(ids,labels):
    by_id={r["view_id"]:r["label"] for r in labels}
    if len(by_id)!=len(labels) or set(ids)!=set(by_id) or not set(by_id.values())<={0,1}:
        raise ValueError("labels must match input IDs exactly and uniquely")
    return np.array([by_id[i] for i in ids],dtype=np.float32)

def infer_unique(model,x,batch_size):
    # Deterministic identical inputs must give identical scores even across
    # matrix-kernel batch shapes; score each unique input once, then expand.
    model.eval()
    unique,inverse=np.unique(x,axis=0,return_inverse=True)
    scores=[]
    with torch.inference_mode():
        for i in range(0,len(unique),batch_size):
            t=torch.from_numpy(unique[i:i+batch_size])
            logits=model(t).flatten()
            scores.extend(torch.sigmoid(logits).double().numpy().tolist())
    out=np.asarray(scores,dtype=float)[inverse]
    if not np.isfinite(out).all(): raise ValueError("nonfinite model scores")
    return out

def write_scores(path,ids,scores):
    with path.open("x",encoding="utf8") as f:
        for i,s in zip(ids,scores):
            f.write(json.dumps({"view_id":i,"score":float(s)},sort_keys=True)+"\n")
    return sha256(path)

def train_seed(data,out,seed,config,vocab,tr_ids,xtrain,ytrain,va_ids,xval,yval,val_labels):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model=TraceTransformer(ModelConfig(vocab_size=len(vocab)+1,max_len=config["max_len"],embedding=config["d_model"],heads=config["nhead"],layers=config["num_layers"],width=config["dim_feedforward"],dropout=config["dropout"]))
    opt=torch.optim.AdamW(model.parameters(),lr=config["learning_rate"],weight_decay=config["weight_decay"])
    loss_fn=torch.nn.BCEWithLogitsLoss()
    xt=torch.from_numpy(xtrain)
    yt=torch.from_numpy(ytrain)
    shuffle=torch.Generator().manual_seed(seed)
    best_ap=-1.; best=None; history=[]; selected=None
    for ep in range(1,config["epochs"]+1):
        model.train()
        indices=torch.randperm(len(xt),generator=shuffle)
        tot=0.0
        for i in range(0,len(xt),config["batch_size"]):
            ix=indices[i:i+config["batch_size"]]
            batch=xt[ix]; target=yt[ix]
            opt.zero_grad(set_to_none=True)
            logits=model(batch).flatten()
            loss=loss_fn(logits,target)
            if not torch.isfinite(loss): raise ValueError("nonfinite loss")
            loss.backward(); opt.step()
            tot+=float(loss.detach())*len(ix)
        vs=infer_unique(model,xval,config["batch_size"])
        ap=float(average_precision_score(yval,vs))
        history.append({"epoch":ep,"train_bce":tot/len(xt),"validation_ap":ap})
        if ap>best_ap:
            best_ap=ap; selected=ep; best=copy.deepcopy(model.state_dict())
        if ep==1 or ep%5==0 or ep==config["epochs"]:
            print(f"seed {seed}, epoch {ep}: training BCE {tot/len(xt):.4f}, validation AP {ap:.4f}",flush=True)
    model.load_state_dict(best)
    vs=infer_unique(model,xval,config["batch_size"])
    assert float(average_precision_score(yval,vs))==best_ap
    val_aligned=align(val_labels,[{"view_id":i,"score":float(s)} for i,s in zip(va_ids,vs)])
    thresholds=choose_thresholds(val_labels,val_aligned)
    if thresholds is None: raise ValueError("validation threshold constraints infeasible")
    directory=out/f"seed_{seed}"; directory.mkdir()
    checkpoint=directory/"model.pt"
    torch.save({"state_dict":best,"vocab":vocab,"config":config,"seed":seed,"selected_epoch":selected},checkpoint)
    val_digest=write_scores(directory/"validation_scores.jsonl",va_ids,vs)
    # Save the entire frozen selection before reading test inputs or labels.
    result={"seed":seed,"selected_epoch":selected,"validation_ap":best_ap,
            "thresholds":thresholds,"history":history,"checkpoint_sha256":sha256(checkpoint),
            "validation_score_sha256":val_digest}
    dump(directory/"frozen_selection.json",result)
    print(f"seed {seed}: frozen epoch {selected}, validation AP={best_ap:.4f}, thresholds=({thresholds['low']:.2f},{thresholds['high']:.2f})",flush=True)
    return result

def test_seed(data,out,result,config,vocab,train_templates,val_templates):
    directory=out/f"seed_{result['seed']}"
    checkpoint=directory/"model.pt"
    assert sha256(checkpoint)==result["checkpoint_sha256"]
    ckpt=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model=TraceTransformer(ModelConfig(vocab_size=len(vocab)+1,max_len=config["max_len"],embedding=config["d_model"],heads=config["nhead"],layers=config["num_layers"],width=config["dim_feedforward"],dropout=config["dropout"]))
    model.load_state_dict(ckpt["state_dict"])
    te_ids,xte=encode_inputs(read_jsonl(data/"test_inputs.jsonl"),vocab,config["padded_width"])
    ts=infer_unique(model,xte,config["batch_size"])
    digest=write_scores(directory/"test_scores.jsonl",te_ids,ts)
    labels=read_jsonl(data/"test_labels.jsonl")
    test_templates={r["template_id"] for r in labels}
    if test_templates&train_templates or test_templates&val_templates or len(test_templates)!=12:
        raise ValueError("template split violation")
    aligned=align(labels,[{"view_id":i,"score":float(s)} for i,s in zip(te_ids,ts)])
    report=evaluate_test(labels,aligned,result["thresholds"])
    if report["hide_both"]["paired"]["ties"]!=384:
        raise AssertionError("dual-hidden identical input pairs did not tie")
    result.update(test_score_sha256=digest,test=report)
    dump(directory/"test_report.json",result)
    print(f"seed {result['seed']}: test AP={report['all']['learned']['average_precision']:.4f}; F1={report['all']['learned']['f1']:.4f}; ranking={report['all']['paired']['pair_ranking_accuracy']:.4f}",flush=True)

def aggregate(rows):
    def stat(v):
        v=np.asarray(v,dtype=float)
        return {"mean":float(v.mean()),"min":float(v.min()),"max":float(v.max()),"std_sample":float(v.std(ddof=1))}
    result={}
    for mask in ("all",*MASKS):
        result[mask]={}
        for name in ("precision","recall","f1","average_precision","false_positive_rate","unresolved_rate","tp","fp"):
            result[mask][name]=stat([r["test"][mask]["learned"][name] for r in rows])
        for name in ("pair_ranking_accuracy","both_correct_at_frozen_thresholds","ties"):
            result[mask][name]=stat([r["test"][mask]["paired"][name] for r in rows])
    result["checker_insufficient_evidence_ap"]=stat([r["test"]["all"]["checker_insufficient_evidence"]["average_precision"] for r in rows])
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"results/agent_sandbox_pilot_v1")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists() or a.report.exists(): p.error("output exists; never overwrite")
    manifest=json.loads((a.data/"manifest.json").read_text())
    frozen=json.loads((ROOT/"results/verification/agent_sandbox_pilot_v1.json").read_text())
    if manifest!=frozen: raise ValueError("pilot not frozen version")
    for name,digest in manifest["sha256"].items():
        if sha256(a.data/name)!=digest: raise ValueError(f"input hash mismatch {name}")
    torch.set_num_threads(CONFIG["cpu_threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tr_inputs=read_jsonl(a.data/"train_inputs.jsonl")
    _,seq=tokens_only(tr_inputs)
    vocab={v:i+1 for i,v in enumerate(sorted({t for row in seq for t in row}))}
    baseline=json.loads((ROOT/"results/verification/agent_sandbox_count_baseline.json").read_text())
    assert set(vocab)==set(baseline["model"]["features"])
    tr_ids,xtr=encode_inputs(tr_inputs,vocab,CONFIG["padded_width"])
    tr=read_jsonl(a.data/"train_labels.jsonl"); va=read_jsonl(a.data/"val_labels.jsonl")
    va_ids,xva=encode_inputs(read_jsonl(a.data/"val_inputs.jsonl"),vocab,CONFIG["padded_width"])
    ytr=label_vector(tr_ids,tr); yva=label_vector(va_ids,va)
    tr_t={r["template_id"] for r in tr}; va_t={r["template_id"] for r in va}
    if tr_t&va_t or (len(tr_t),len(va_t),len(xtr),len(xva))!=(36,12,11520,3840): raise ValueError("unexpected split")
    a.out.mkdir(parents=True); dump(a.out/"fixed_protocol.json",CONFIG)
    print("Fixed protocol:",CONFIG,flush=True)
    rows=[train_seed(a.data,a.out,s,CONFIG,vocab,tr_ids,xtr,ytr,va_ids,xva,yva,va) for s in CONFIG["seeds"]]
    # Freeze ALL five runs prior to evaluating any test predictions, and
    # do not change architecture/epochs/thresholds based on test results.
    print("All checkpoints and thresholds frozen. Beginning test scoring.",flush=True)
    for row in rows: test_seed(a.data,a.out,row,CONFIG,vocab,tr_t,va_t)
    report={"scope":"synthetic one-request precedence pilot; descriptive repeated-seed evaluation on fixed held-out templates, not real telemetry",
        "protocol":CONFIG,"versions":{k:version(k) for k in ("torch","numpy","scikit-learn","scipy")},
        "input_sha256":manifest["sha256"],"training_vocab":vocab,
        "split_counts":{"train_views":len(tr),"validation_views":len(va),"test_views":3840},
        "per_seed":rows,"summary":aggregate(rows)}
    dump(a.report,report)
    print("Aggregate:",json.dumps(report["summary"]["all"]),flush=True)

if __name__=="__main__":main()
