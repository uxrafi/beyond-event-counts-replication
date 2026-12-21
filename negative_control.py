"""Independent negative control: frozen original-grid retained count classifier."""
import argparse,json
from pathlib import Path
import numpy as np
from independent_hdfs.counts import retained_counts,fit_counts
from independent_hdfs.permutation import shuffle_valid
from independent_hdfs.metrics import evaluate

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--data",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    splits=("train","val","test"); d=a.data
    x={s:np.load(d/f"X_{s}.npy",allow_pickle=False) for s in splits}
    y={s:np.load(d/f"y_{s}.npy",allow_pickle=False) for s in splits}
    lens={s:np.load(d/f"len_{s}.npy",allow_pickle=False) for s in splits}
    features={s:retained_counts(x[s],31) for s in splits}
    model,selected,grid=fit_counts(features["train"],y["train"],features["val"],y["val"])
    original=model.predict_proba(features["test"])[:,1]
    checks={}
    for seed in range(42,47):
        checks[str(seed)]={}
        for i,s in enumerate(splits):
            sh=shuffle_valid(x[s],lens[s],seed,i)
            f=retained_counts(sh,31)
            assert np.array_equal(sh==0,x[s]==0)
            assert np.array_equal(f,features[s])
            result={"traces":len(sh),"exact_count_invariance":True,"exact_padding_invariance":True,"unchanged_y_and_lengths":True}
            if s=="test":
                assert np.array_equal(model.predict_proba(f)[:,1],original)
                result["exact_score_invariance"]=True
            checks[str(seed)][s]=result
    a.out.write_text(json.dumps({"selected":selected,"grid":grid,"original_test":evaluate(y["test"],original),"checks":checks},indent=2)+"\n")
    print("PASS: all 5 seeds x 3 splits, exact count/padding invariance and exact test-score invariance")
