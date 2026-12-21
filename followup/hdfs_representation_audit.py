"""Exact representation-equivalence audit for the archived HDFS split.

A deterministic classifier cannot distinguish two examples with identical
inputs. This script groups by exact event counts and exact ordered tokens,
computes finite-sample oracle ceilings, and measures train/test feature
overlap. It does not fit or test a predictive model. Full untruncated data
are checked against every retained prefix, block ID and archived label.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import platform
import re
import numpy as np

if __package__:
    from .replication_utils import ROOT, SPLITS, count_vectors, load_dataset, sha256
else:
    from replication_utils import ROOT, SPLITS, count_vectors, load_dataset, sha256

EVENT_RE = re.compile(r"E\d+")
TOKEN_IDS = {f"E{i}": i + 1 for i in range(1, 30)}


def row_groups(x):
    """Exact fixed-width byte rows (not a hash or rounding approximation)."""
    x = np.ascontiguousarray(x)
    if x.ndim != 2:
        raise ValueError("expected matrix")
    key = x.view(np.dtype((np.void, x.shape[1] * x.dtype.itemsize))).ravel()
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    return inverse.astype(np.int32), first


def retained_counts(x, block=8192):
    # UNK absent by load_dataset; use actual event IDs 2..30, exclude PAD/UNK.
    result = np.concatenate([
        count_vectors(x[i:i+block])[:,1:].astype(np.uint16)
        for i in range(0,len(x),block)
    ])
    if not np.array_equal(result.sum(axis=1), (x != 0).sum(axis=1)):
        raise ValueError("count sum does not match retained tokens")
    return result


def class_counts(group_ids, y, n_groups):
    n = np.bincount(group_ids, minlength=n_groups)
    p = np.bincount(group_ids[y == 1], minlength=n_groups)
    return n-p, p


def best_empirical_f1(neg, pos):
    """Maximum sample F1 over arbitrary group-constant 0/1 assignments.

    The optimum predicts positive on a prefix of groups sorted by their
    observed positive proportion. This follows from the F1 inclusion rule
    p(y=1|group) >= F1*/2. Ties at the optimum may be assigned either way.
    Uses the labels in the analyzed partition; NOT a predictive estimate.
    """
    active = (neg + pos) > 0
    neg, pos = neg[active], pos[active]
    total_pos = int(pos.sum())
    if not total_pos:
        return None
    ix = np.argsort(-(pos / (neg + pos)), kind="stable")
    tp = np.cumsum(pos[ix])
    fp = np.cumsum(neg[ix])
    return float(np.max(2*tp/(total_pos + tp + fp)))


def summary(neg, pos):
    active = (neg+pos)>0
    mixed = (neg>0)&(pos>0)
    n = int((neg+pos).sum())
    minimum = int(np.minimum(neg,pos).sum())
    return {
        "traces": n,
        "anomalous_traces": int(pos.sum()),
        "distinct_representations": int(active.sum()),
        "mixed_label_groups": int(mixed.sum()),
        "normal_traces_in_mixed_groups": int(neg[mixed].sum()),
        "anomalous_traces_in_mixed_groups": int(pos[mixed].sum()),
        "traces_in_mixed_groups": int((neg[mixed]+pos[mixed]).sum()),
        "opposite_label_trace_pairs": int((neg[mixed]*pos[mixed]).sum()),
        "minimum_empirical_errors": minimum,
        "maximum_empirical_accuracy": 1-minimum/n if n else None,
        "maximum_empirical_f1": best_empirical_f1(neg,pos),
    }


def representation_audit(count_ids, order_ids, order_first, y, split_slices):
    """Order partitions refine count partitions; compute label conflict bounds."""
    n_c, n_o = int(count_ids.max())+1, int(order_ids.max())+1
    order_parent = count_ids[order_first]
    if not np.array_equal(order_parent[order_ids], count_ids):
        raise ValueError("ordered representation does not refine count representation")
    outputs = {}
    for name, sel in {**split_slices, "pooled":slice(None)}.items():
        cn,cp = class_counts(count_ids[sel],y[sel],n_c)
        on,op = class_counts(order_ids[sel],y[sel],n_o)
        cmix=(cn>0)&(cp>0)
        omix=(on>0)&(op>0)
        min_order_by_count = np.bincount(order_parent,weights=np.minimum(on,op),minlength=n_c).astype(np.int64)
        if np.any(min_order_by_count > np.minimum(cn,cp)):
            raise AssertionError("refinement increased minimum errors")
        refined = np.minimum(cn,cp)>min_order_by_count
        # Some mixed count groups are completely clean after refinement, others
        # retain an ordered-sequence collision; order may reduce some errors
        # without eliminating them.
        outputs[name] = {
            "counts":summary(cn,cp),
            "ordered":summary(on,op),
            "mixed_count_groups_fully_separable_by_order":int(np.sum(cmix & (min_order_by_count==0))),
            "mixed_count_groups_with_fewer_errors_by_order":int(np.sum(cmix & refined)),
            "mixed_count_groups_remaining_ambiguous_with_order":int(np.sum(cmix & (min_order_by_count>0))),
            "minimum_error_reduction_under_order_refinement":int(np.minimum(cn,cp).sum()-np.minimum(on,op).sum()),
        }
    return outputs


def train_overlap(groups,y,slices):
    """Descriptive test overlap, not a train-derived score or prediction."""
    n_groups=int(groups.max())+1
    tr=slices["train"]; te=slices["test"]
    tn,tp=class_counts(groups[tr],y[tr],n_groups)
    g=groups[te]; yy=y[te]; pos=yy==1
    seen=(tn[g]+tp[g])>0
    train_mixed=(tn[g]>0)&(tp[g]>0)
    train_pure_normal=(tn[g]>0)&(tp[g]==0)
    train_pure_anomaly=(tp[g]>0)&(tn[g]==0)
    opposite_pure=(train_pure_normal & pos)|(train_pure_anomaly & ~pos)
    return {
        "test_traces":len(g),
        "seen_in_train":int(seen.sum()),
        "unseen_in_train":int((~seen).sum()),
        "test_anomalies_seen_in_train":int((seen&pos).sum()),
        "test_anomalies_unseen_in_train":int((~seen&pos).sum()),
        "test_traces_in_train_mixed_groups":int(train_mixed.sum()),
        "test_traces_opposite_to_pure_train_label":int(opposite_pure.sum()),
        "test_anomalies_opposite_to_pure_train_label":int((opposite_pure&pos).sum()),
        "distinct_test_groups_seen_in_train":int(len(np.unique(g[seen]))),
        "distinct_test_groups_unseen_in_train":int(len(np.unique(g[~seen]))),
    }


def load_full(raw_dir,block_ids,x,y,lens):
    """Recover full sequences, verifying exact prefix, ID, label and count of blocks."""
    idx={bid:i for i,bid in enumerate(block_ids)}
    full=np.zeros((len(x),29),dtype=np.uint16)
    full_order=np.zeros(len(x),dtype=np.int32)
    full_first=[]
    full_lengths=np.zeros(len(x),dtype=np.uint16)
    seen=np.zeros(len(x),dtype=bool)
    order_map={}
    with (raw_dir/"Event_traces.csv").open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            i=idx[row["BlockId"]]
            if seen[i]:
                raise ValueError("duplicate raw block")
            seq=bytes(TOKEN_IDS[t] for t in EVENT_RE.findall(row["Features"]))
            if len(seq)>np.iinfo(np.uint16).max:
                raise ValueError("trace length overflow")
            actual=min(len(seq),x.shape[1])
            if actual != lens[i] or seq[:actual]!=x[i,:actual].tobytes():
                raise ValueError("raw retained prefix mismatch")
            full_lengths[i]=len(seq)
            for token,n in Counter(seq).items():
                full[i,token-2]=n
            group=order_map.get(seq)
            if group is None:
                group=len(order_map)
                order_map[seq]=group
                full_first.append(i)
            full_order[i]=group
            seen[i]=True
    if not seen.all():
        raise ValueError("missing raw blocks")
    seen[:]=False
    label_map={"Normal":0,"Anomaly":1}
    with (raw_dir/"anomaly_label.csv").open(newline="",encoding="utf-8") as f:
        for row in csv.DictReader(f):
            i=idx[row["BlockId"]]
            if seen[i] or y[i]!=label_map[row["Label"]]:
                raise ValueError("duplicate label or archived label mismatch")
            seen[i]=True
    if not seen.all() or not np.array_equal(full.sum(axis=1),full_lengths):
        raise ValueError("full raw label/count validation failed")
    return full,full_order,np.asarray(full_first,dtype=np.int64),full_lengths


def pooled_examples(counts,count_ids,order_ids,x,y):
    """One opposite-label pair per ambiguity type, without block identifiers."""
    n_c=int(count_ids.max())+1; n_o=int(order_ids.max())+1
    cn,cp=class_counts(count_ids,y,n_c)
    on,op=class_counts(order_ids,y,n_o)
    mixed=np.flatnonzero((cn>0)&(cp>0))
    ent=[]
    for g in mixed:
        rows=np.flatnonzero(count_ids==g)
        z=counts[rows[0]]
        sub=np.unique(order_ids[rows])
        normal=rows[y[rows]==0]; anomal=rows[y[rows]==1]
        row={"counts":{f"E{i+1}":int(v) for i,v in enumerate(z) if v},
             "normal":len(normal),"anomalous":len(anomal),
             "distinct_ordered_patterns":len(sub),
             "mixed_ordered_patterns":int(np.sum((on[sub]>0)&(op[sub]>0))),
             "minimum_count_errors":min(len(normal),len(anomal)),
             "minimum_ordered_errors":int(np.minimum(on[sub],op[sub]).sum())}
        # Find a pair that differs in order, if one exists.
        p0=int(normal[0])
        diff=anomal[order_ids[anomal]!=order_ids[p0]]
        if len(diff)==0:
            p1=int(anomal[0])
            diff0=normal[order_ids[normal]!=order_ids[p1]]
            if len(diff0):
                p0=int(diff0[0]); diff=np.array([p1])
        if len(diff):
            p1=int(diff[0])
            row["different_order_example"]={
                "normal":[f"E{t-1}" for t in x[p0] if t],
                "anomalous":[f"E{t-1}" for t in x[p1] if t]}
        shared=sub[(on[sub]>0)&(op[sub]>0)]
        if len(shared):
            r=int(rows[order_ids[rows]==shared[0]][0])
            row["identical_order_example"]=[f"E{t-1}" for t in x[r] if t]
        ent.append(row)
    return ent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data/sequences")
    p.add_argument("--raw",type=Path,default=ROOT/"data/raw")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error("output already exists")
    meta,arrays=load_dataset(a.data)
    split_ids=json.loads((a.data/"splits.json").read_text())
    x=np.concatenate([arrays[s][0] for s in SPLITS]).astype(np.uint8)
    y=np.concatenate([arrays[s][1] for s in SPLITS]).astype(np.uint8)
    lens=np.concatenate([arrays[s][2] for s in SPLITS])
    del arrays
    slices={}; start=0
    for s in SPLITS:
        stop=start+len(split_ids[s])
        slices[s]=slice(start,stop)
        start=stop
    print("Grouping retained counts and exact ordered sequences",flush=True)
    counts=retained_counts(x)
    cg,_=row_groups(counts); og,ofirst=row_groups(x)
    retained={"partitions":representation_audit(cg,og,ofirst,y,slices),
              "test_overlap_with_training":{"counts":train_overlap(cg,y,slices),"ordered":train_overlap(og,y,slices)},
              "pooled_mixed_count_group_details":pooled_examples(counts,cg,og,x,y)}
    print("Checking full raw traces against all archived prefixes and labels",flush=True)
    block_ids=[b for s in SPLITS for b in split_ids[s]]
    full,folg,fofirst,full_len=load_full(a.raw,block_ids,x,y,lens)
    nclip=int(np.sum(full_len>x.shape[1]))
    if nclip!=meta["n_truncated"] or not np.array_equal(full[full_len<=x.shape[1]],counts[full_len<=x.shape[1]]):
        raise AssertionError("unexpected truncation/full-count discrepancy")
    fcg,_=row_groups(full)
    full_result={"partitions":representation_audit(fcg,folg,fofirst,y,slices),
                 "test_overlap_with_training":{"counts":train_overlap(fcg,y,slices),"ordered":train_overlap(folg,y,slices)}}
    result={
        "status":"completed_descriptive_representation_audit_not_model_evaluation",
        "scope":"archived HDFS v1 split; anomaly labels; exact count and exact order equality with no model fitting",
        "python":platform.python_version(),"numpy":np.__version__,
        "n":len(y),"truncated":nclip,"full_token_max":int(full_len.max()),
        "raw_prefix_and_label_validation":"all block IDs, retained prefixes, lengths and labels match",
        "input_sha256":{f.name:sha256(f) for f in (
            *[a.data/f"{key}_{s}.npy" for s in SPLITS for key in ("X","y","len")],
            a.data/"splits.json",a.data/"vocab.json",a.data/"metadata.json",
            a.raw/"Event_traces.csv",a.raw/"anomaly_label.csv")},
        "retained":retained,"full_untruncated":full_result,
        "interpretation":[
            "mixed-label groups establish feature-level ambiguity on the analyzed sample",
            "minimum errors and maximum F1/accuracy are label-derived empirical oracle bounds; not fitted-model scores or estimates of population Bayes error",
            "exact order refines count groups; improvement in oracle error does not measure a neural model's dependence on order",
            "pooled groups include training, validation and test labels; they do not constitute a new held-out evaluation",
            "train/test exact feature overlap is not duplicate block IDs; it limits claims of novel-pattern generalization",
        ],
    }
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    for scope,v in (("retained",retained),("full",full_result)):
        print(scope,flush=True)
        for name,d in v["partitions"].items():
            print(name, "counts",d["counts"],"ordered",d["ordered"],flush=True)
        print("train/test overlap",v["test_overlap_with_training"],flush=True)
    print("Wrote",a.out,flush=True)


if __name__=="__main__":
    main()
