"""Post-hoc CPU sensitivity of the logistic regularization grid, with validation selection only."""
import argparse, json, platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from independent_hdfs.counts import retained_counts, compressed_fit_matrix
from independent_hdfs.metrics import evaluate

def run(data):
    y={s:np.load(data/f"y_{s}.npy",allow_pickle=False) for s in ("train","val","test")}
    vocab=len(json.loads((data/"vocab.json").read_text()))
    result={"note":"Post-hoc grid extension; only validation ROC-AUC chooses C; threshold 0.5; earlier lookup model unchanged.",
            "numpy":np.__version__,"sklearn":sklearn.__version__,"python":platform.python_version(),"variants":{}}
    for kind in ("retained","full"):
        x={}
        for s in y:
            x[s]=retained_counts(np.load(data/f"X_{s}.npy",mmap_mode="r",allow_pickle=False),vocab) if kind=="retained" else np.load(data/f"full_counts_{s}.npy",allow_pickle=False)
        xf,yf,w=compressed_fit_matrix(x["train"],y["train"])
        rows=[]; best=None; model=None
        for c in (.01,.1,1.,10.,100.,1000.):
            m=LogisticRegression(C=c,solver="lbfgs",max_iter=1000,random_state=42)
            m.fit(xf,yf,sample_weight=w)
            row={"C":c,"validation_roc_auc":float(roc_auc_score(y["val"],m.predict_proba(x["val"])[:,1])),"iterations":int(m.n_iter_[0])}
            rows.append(row)
            if best is None or row["validation_roc_auc"]>best["validation_roc_auc"]:
                best,model=row,m
        result["variants"][kind]={"selected":best,"grid":rows,"test":evaluate(y["test"],model.predict_proba(x["test"])[:,1])}
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    r=run(a.data); a.out.write_text(json.dumps(r,indent=2)+"\n"); print(json.dumps(r,indent=2))
