from pathlib import Path
import json, hashlib, numpy as np
from sklearn.metrics import average_precision_score
from scipy.stats import t
import argparse
parser=argparse.ArgumentParser(description='Post hoc, descriptive matched-recall diagnostic. No model fitting or threshold selection for deployment.')
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--results',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
S=args.results; D=args.data
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
y=np.load(D/'y_test.npy',allow_pickle=False).ravel().astype(int)
assert len(y)==57507 and y.sum()==1684
r=json.loads((S/'final_cpu_analysis/analysis.json').read_text()); assert r['strata']['exact_seen']['n']==56302 and r['strata']['exact_unseen']['n']==1205
rows=[]; targets=[.99,.995,.999]
for seed in range(42,47):
    for c in ('C1','C2','C3','C4'):
        root=S/('hdfs_order_c4_gpu' if c=='C4' else 'hdfs_order_gpu'); protocol=json.loads((root/'protocol.json').read_text())
        assert all(sha(D/n)==h for n,h in protocol['input_sha256'].items())
        f=root/f'seed_{seed}'; m=json.loads((f/'metrics.json').read_text())[c]; sp=f/f'{c}_scores.npy'; assert sha(sp)==m['scores_sha256']
        p=np.load(sp,allow_pickle=False).ravel(); assert len(p)==len(y) and np.isfinite(p).all()
        pos=np.sort(p[y==1])[::-1]
        for target in targets:
            k=int(np.ceil(target*len(pos))); threshold=float(pos[k-1]); pred=p>=threshold
            tp=int((pred & (y==1)).sum()); fp=int((pred & (y==0)).sum()); fn=int(y.sum()-tp)
            rows.append(dict(seed=seed,condition=c,target_recall=target,threshold=threshold,actual_recall=tp/int(y.sum()),fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn)))
summary={}
for target in targets:
    s={}
    for c in ('C1','C2','C3','C4'):
        subset=[v for v in rows if v['condition']==c and v['target_recall']==target]; s[c]={k:float(np.mean([v[k] for v in subset])) for k in ('actual_recall','fp','fn','f1')}
    d=np.array([next(v['fp'] for v in rows if v['seed']==seed and v['condition']=='C1' and v['target_recall']==target)-next(v['fp'] for v in rows if v['seed']==seed and v['condition']=='C4' and v['target_recall']==target) for seed in range(42,47)])
    s['C1_minus_C4_fp']={'per_seed':d.tolist(),'mean':float(d.mean()),'descriptive_95pct_t_interval':[float(d.mean()-t.ppf(.975,4)*d.std(ddof=1)/np.sqrt(5)),float(d.mean()+t.ppf(.975,4)*d.std(ddof=1)/np.sqrt(5))]}; summary[str(target)]=s
out={'status':'post hoc matched-recall diagnostic on test rankings; not validation-selected thresholds, not an operating point or a replacement for the primary test','target_recall':targets,'tie_rule':'highest observed positive score threshold attaining at least target recall; ties included','rows':rows,'summary':summary}
with args.out.open('x') as f: json.dump(out,f,indent=2)
print(json.dumps(out['summary'],indent=2)); print('PASS: score and input hashes verified, 20 conditions, 3 recall targets; no model fitting.')