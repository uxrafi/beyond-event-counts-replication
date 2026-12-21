"""Standalone helpers: no imports from the original course implementation."""
import json,hashlib
from pathlib import Path
import numpy as np
from independent_hdfs.metrics import evaluate
from independent_hdfs.counts import retained_counts

ROOT=Path(__file__).resolve().parents[1]
SPLITS=("train","val","test")
DEFAULT_SEEDS=(42,43,44,45,46)
EXPECTED={"train":(460048,13470),"val":(57506,1684),"test":(57507,1684)}
def sha256(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
def count_vectors(x):
    return np.column_stack(((x==1).sum(axis=1,dtype=np.int32),retained_counts(x,31)))
def load_dataset(data):
    meta=json.loads((data/"metadata.json").read_text())
    ids=json.loads((data/"splits.json").read_text())
    vocab=json.loads((data/"vocab.json").read_text())
    if len(vocab)!=31 or sum(len(v) for v in ids.values())!=575061 or len(set(sum(ids.values(),[])))!=575061:
        raise ValueError("Wrong vocabulary or split manifest")
    arrays={}
    for s,(n,pos) in EXPECTED.items():
        x,y,lens=[np.load(data/f"{k}_{s}.npy",allow_pickle=False) for k in ("X","y","len")]
        if x.shape!=(n,50) or len(y)!=n or y.sum()!=pos or len(ids[s])!=n or np.any(x==1) or np.any(x>30) or np.any(x<0) or not np.array_equal(x!=0,np.arange(50)[None,:]<lens[:,None]):
            raise ValueError("Wrong archived data")
        arrays[s]=(x,y,lens)
    return meta,arrays
def compute_metrics(y,s):
    r=evaluate(y,s)
    return {"threshold":.5,"n":r["n"],"n_pos":r["positive"],"accuracy":(r["tp"]+r["tn"])/r["n"],"precision":r["precision"],"recall":r["recall"],"f1":r["f1"],"roc_auc":r["roc_auc"],"pr_auc":r["ap"],"confusion":{k:r[k] for k in ("tn","fp","fn","tp")}}
