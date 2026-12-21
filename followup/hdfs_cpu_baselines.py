"""Training-only lookup and count-vector-disjoint logistic regression.

Use archived split for lookup; five deterministic StratifiedGroupKFold folds,
with the next fold for validation and other three for training, for the
novel-count sensitivity analysis. No model is tuned on its test fold.
"""
from __future__ import annotations
import argparse
from importlib.metadata import version
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
if __package__:
    from .replication_utils import ROOT, SPLITS, load_dataset, sha256, dump
    from .hdfs_representation_audit import row_groups, retained_counts, class_counts
else:
    from replication_utils import ROOT, SPLITS, load_dataset, sha256, dump
    from hdfs_representation_audit import row_groups, retained_counts, class_counts
sys.path.insert(0,str(ROOT))
from replication_utils import compute_metrics

C_GRID = (0.01,0.1,1.,10.,100.)
N_FOLDS = 5

def lookup_scores(g_train,y_train,g_query,n_groups,fallback=None):
    neg,pos=class_counts(g_train,y_train,n_groups)
    n=neg+pos
    seen=n[g_query]>0
    base=np.full(len(g_query),float(np.mean(y_train))) if fallback is None else np.asarray(fallback,dtype=float).copy()
    if base.shape!=(len(g_query),):
        raise ValueError("invalid fallback")
    base[seen]=pos[g_query[seen]]/n[g_query[seen]]
    return base,seen

def fit_selected(vectors,g,y,train,val):
    # The uncompressed objective is mathematically identical: each unique
    # count/label row is weighted by its training multiplicity and the class
    # weight n_train/(2*n_class). No validation/test labels enter fitting.
    n_groups=len(vectors)
    neg,pos=class_counts(g[train],y[train],n_groups)
    if min(neg.sum(),pos.sum())==0 or len(np.unique(y[val]))!=2:
        raise ValueError("train/validation must contain both labels")
    active=np.concatenate([neg>0,pos>0])
    xfit=np.tile(vectors,(2,1))[active]
    yfit=np.repeat([0,1],n_groups)[active]
    n=len(train)
    w=np.concatenate([neg*n/(2*neg.sum()),pos*n/(2*pos.sum())])[active]
    grid=[]; best=None; chosen=None
    for c in C_GRID:
        model=LogisticRegression(C=c,max_iter=1000,solver='lbfgs',tol=1e-4)
        model.fit(xfit,yfit,sample_weight=w)
        if model.n_iter_[0]>=1000:
            raise RuntimeError("logistic regression did not converge")
        score=model.predict_proba(vectors)[:,1]
        auc=float(roc_auc_score(y[val],score[g[val]]))
        grid.append({"C":c,"validation_roc_auc":auc,
                     "validation_average_precision":float(average_precision_score(y[val],score[g[val]]))})
        if best is None or auc>best:
            chosen=(c,score); best=auc
    return chosen[0],chosen[1],grid

def summarize_split(g,y,ix):
    return {"traces":len(ix),"anomalies":int(y[ix].sum()),"count_groups":len(np.unique(g[ix])),
            "anomaly_fraction":float(y[ix].mean())}

def safe_metrics(y,score):
    if len(np.unique(y))!=2:
        return {"n":len(y),"n_pos":int(y.sum()),"reason":"both labels required for ROC-AUC/AP"}
    return compute_metrics(y,score)

def grouped_folds(g,y):
    splitter=StratifiedGroupKFold(n_splits=N_FOLDS,shuffle=False)
    folds=[test for _,test in splitter.split(np.zeros(len(y),dtype=np.int8),y,g)]
    if not np.array_equal(np.sort(np.concatenate(folds)),np.arange(len(y))):
        raise AssertionError("not exact out-of-fold coverage")
    for i,test in enumerate(folds):
        val=folds[(i+1)%N_FOLDS]
        train=np.concatenate([f for j,f in enumerate(folds) if j not in (i,(i+1)%N_FOLDS)])
        sets=[set(g[ix]) for ix in (train,val,test)]
        if any(a&b for j,a in enumerate(sets) for b in sets[j+1:]):
            raise AssertionError("count vector overlap")
        yield train,val,test

def run(data):
    _,arrays=load_dataset(data)
    counts=np.concatenate([retained_counts(arrays[s][0]) for s in SPLITS])
    y=np.concatenate([arrays[s][1] for s in SPLITS])
    g,first=row_groups(counts)
    vectors=counts[first].astype(np.float64)
    idx=np.split(np.arange(len(y)),np.cumsum([len(arrays[s][1]) for s in SPLITS])[:-1])
    tr,va,te=idx
    c,p,grid=fit_selected(vectors,g,y,tr,va)
    prior,seen=lookup_scores(g[tr],y[tr],g[te],len(vectors))
    hybrid,seen2=lookup_scores(g[tr],y[tr],g[te],len(vectors),p[g[te]])
    assert np.array_equal(seen,seen2)
    old={"splits":{s:summarize_split(g,y,i) for s,i in zip(SPLITS,idx)},
         "selected_C":c,"validation_grid":grid,
         "test":{"clipped_logistic":safe_metrics(y[te],p[g[te]]),
                 "lookup_prior_fallback":safe_metrics(y[te],prior),
                 "lookup_logistic_fallback":safe_metrics(y[te],hybrid)},
         "train_seen_traces":int(seen.sum()),"train_unseen_traces":int((~seen).sum()),
         "seen_test":{key:safe_metrics(y[te][seen],score[seen]) for key,score in
             [("lookup",prior),("logistic",p[g[te]])]},
         "unseen_test":{key:safe_metrics(y[te][~seen],score[~seen]) for key,score in
             [("lookup_prior",prior),("lookup_logistic",hybrid)]}}
    print("Archived test",[(k,v.get("f1"),v.get("pr_auc")) for k,v in old["test"].items()],flush=True)
    rows=[]; oof=np.full(len(y),np.nan)
    for i,(t,v,e) in enumerate(grouped_folds(g,y)):
        info={s:summarize_split(g,y,ix) for s,ix in zip(SPLITS,(t,v,e))}
        if any(not 0<d["anomalies"]<d["traces"] for d in info.values()):
            raise ValueError(f"fold {i} cannot support both-class evaluation: {info}")
        c,p,grid=fit_selected(vectors,g,y,t,v)
        fallback,seen=lookup_scores(g[t],y[t],g[e],len(vectors))
        assert not seen.any()
        oof[e]=p[g[e]]
        row={"fold":i,"splits":info,"count_group_intersections":0,"selected_C":c,
             "validation_grid":grid,"test":safe_metrics(y[e],oof[e]),
             "lookup_prior_fallback":safe_metrics(y[e],fallback)}
        rows.append(row)
        print(f"Fold {i}: {info['test']}, F1={row['test']['f1']:.4f}, AP={row['test']['pr_auc']:.4f}",flush=True)
    assert np.isfinite(oof).all()
    grouped={"folds":rows,"pooled_out_of_fold":safe_metrics(y,oof),
             "fold_mean":{m:float(np.mean([r["test"][m] for r in rows])) for m in ("precision","recall","f1","roc_auc","pr_auc")},
             "fold_range":{m:[float(min(r["test"][m] for r in rows)),float(max(r["test"][m] for r in rows))] for m in ("f1","pr_auc")}}
    return {"scope":"same 29 retained counts as HDFS Transformer; training-only empirical lookup; novel-count cross-validation",
            "protocol":{"lookup":"training positive fraction, training prevalence if unseen; hybrid uses frozen logistic score if unseen",
                        "threshold":0.5,"C_grid":C_GRID,"selection":"max validation ROC-AUC, first C on ties",
                        "grouped_split":"five StratifiedGroupKFold(shuffle=False) folds grouped by exact count vector; next fold validation, other three training; each test trace exactly once",
                        "note":"not archived split, fold sizes/prevalence differ, AP and F1 depend on prevalence; pooled scores from different models"},
            "input_sha256":{p.name:sha256(p) for p in sorted(data.iterdir()) if p.suffix in {".json",".npy"}},
            "versions":{k:version(k) for k in ("numpy","scikit-learn","scipy")},
            "archived_split":old,"count_group_disjoint":grouped}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data/sequences")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): p.error("output already exists")
    dump(a.out,run(a.data))

if __name__=="__main__": main()
