# FINAL ANALYSIS ONLY: CPU, no model fitting, preserve all original artifacts.
import numpy as np, json, hashlib
from pathlib import Path
from scipy.stats import t
from sklearn.metrics import average_precision_score, roc_auc_score
from collections import defaultdict
from threadpoolctl import threadpool_limits
threadpool_limits(2)
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--results',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
D=args.data; A=args.results/'hdfs_order_gpu'; B=args.results/'hdfs_order_c4_gpu'
seeds=list(range(42,47)); conditions=['C1','C2','C3','C4']; sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for folder in [A,B]:
    assert json.loads((folder/'status.json').read_text())['state']=='complete'
    protocol=json.loads((folder/'protocol.json').read_text()); assert protocol['seeds']==seeds and protocol['epochs']==12 and protocol['batch']==512
    assert all(sha(D/n)==h for n,h in protocol['input_sha256'].items())
y=np.load(D/'y_test.npy').ravel().astype(int); yt=np.load(D/'y_train.npy').ravel().astype(int)
x=np.load(D/'X_test.npy'); xt=np.load(D/'X_train.npy'); assert (len(y),sum(y))==(57507,1684)
rows=[]; P=np.empty((5,4,len(y))); inv=[]
for si,s in enumerate(seeds):
    for ci,c in enumerate(conditions):
        f=(B if c=='C4' else A)/f'seed_{s}'; m=json.loads((f/'metrics.json').read_text())[c]; sp=f/f'{c}_scores.npy'; cp=f/f'{"C1" if c=="C2" else c}.pt'
        assert sha(sp)==m['scores_sha256'] and sha(cp)==m['checkpoint_sha256']
        p=np.load(sp).ravel(); assert len(p)==len(y) and np.isfinite(p).all(); P[si,ci]=p
        z=p>=.5; tp=int(sum(z & (y==1))); fp=int(sum(z & (y==0))); fn=int(sum(~z & (y==1))); tn=int(sum(~z & (y==0)))
        f1=2*tp/(2*tp+fp+fn); ap=float(average_precision_score(y,p)); roc=float(roc_auc_score(y,p))
        assert [tp,fp,fn,tn]==[m[k] for k in ('tp','fp','fn','tn')]; assert np.allclose([f1,ap,roc],[m[k] for k in ('f1','ap','roc_auc')],atol=1e-10,rtol=0)
        rows.append(dict(seed=s,condition=c,f1=f1,ap=ap,roc_auc=roc,tp=tp,fp=fp,fn=fn,tn=tn))
        if c=='C4':
            v=json.loads((f/'invariance.json').read_text()); assert v['n']==len(y) and v['max_absolute_score_difference']<=1e-5; inv.append(v['max_absolute_score_difference'])
print('All 20 score files, checkpoint hashes, data hashes and metrics verified.',flush=True)
R={}; R['rows']=rows; R['max_invariance_error']=max(inv)
M=np.array([[r['f1'],r['ap']] for r in rows]).reshape(5,4,2); R['means']=M.mean(axis=0).tolist(); R['contrasts']={}
for j in range(1,4):
    for k,name in enumerate(['F1','AP']):
        d=M[:,0,k]-M[:,j,k]; mean=d.mean(); se=d.std(ddof=1)/np.sqrt(5); ci=lambda q:[float(mean-t.ppf(q,4)*se),float(mean+t.ppf(q,4)*se)]
        R['contrasts'][f'C1-C{j+1} {name}']=dict(mean=float(mean),ci95=ci(.975),ci90=ci(.95),equivalence={str(m):bool(ci(.95)[0]>-m and ci(.95)[1]<m) for m in [.0025,.005,.01]})
# Exact count groups: sorted padded rows retain the same count equivalence as explicit counts.
train_count=np.sort(xt,axis=1); test_count=np.sort(x,axis=1)
key=lambda r:r.tobytes()
seen_seq={key(r) for r in xt}; ct=defaultdict(int)
for r,label in zip(train_count,yt): ct[key(r)] |= 1<<int(label)
seq=np.array([key(r) in seen_seq for r in x]); tc=np.array([ct.get(key(r),0) for r in test_count]); del train_count, seen_seq, ct
_,g=np.unique(test_count,axis=0,return_inverse=True); g=g.ravel(); G=int(g.max()+1); gs=np.bincount(g); gp=np.bincount(g,weights=y); gn=gs-gp
assert G==253 and sum(gp>0)==135 and sum(gn>0)==118 and sum((gp>0)&(gn>0))==0
assert int(seq.sum())==56299 or round(seq.mean()*100,2)==97.90
assert int((tc>0).sum())==57484 and int((tc==3).sum())==55
R['groups']=dict(n=G,positive=int(sum(gp>0)),normal=int(sum(gn>0)),sizes=np.quantile(gs,[0,.25,.5,.75,1]).tolist())
Z=P>=.5; R['strata']={}
for name,mask in [('all',np.ones(len(y),bool)),('exact_seen',seq),('exact_unseen',~seq),('count_seen',tc>0),('count_unseen',tc==0),('train_pure', (tc==1)|(tc==2)),('train_mixed',tc==3)]:
    out=dict(n=int(mask.sum()),positive=int(y[mask].sum()),models={}); yy=y[mask]; both=len(np.unique(yy))==2
    for j,c in enumerate(conditions):
        rr=[]
        for i in range(5):
            z=Z[i,j,mask]; pp=P[i,j,mask]; tp=int(sum(z & (yy==1))); fp=int(sum(z & (yy==0))); fn=int(sum(~z & (yy==1)))
            err=z!=yy; err1=Z[i,0,mask]!=yy
            rr.append(dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if both else None,ap=float(average_precision_score(yy,pp)) if both else None,c1_only_wrong=int(sum(err1&~err)),other_only_wrong=int(sum(~err1&err))))
        out['models'][c]=rr
    R['strata'][name]=out
print('Strata verified; running paired count-group bootstrap.',flush=True)
# Shared bootstrap group multiplicities; exact weighted AP evaluated at positive score thresholds (tie-aware).
rng=np.random.default_rng(20261218); N=2000
W=rng.multinomial(G,np.full(G,1/G),size=N)
valid=(W@gp>0)&(W@gn>0); W0=W[valid]
W1=np.zeros((N,G),dtype=int)
for mask in [gp>0,gn>0]:
    ng=int(mask.sum()); W1[:,mask]=rng.multinomial(ng,np.full(ng,1/ng),size=N)
weights=np.vstack([W0,W1]).astype(float); N0=len(W0)
F=np.empty((len(weights),5,4)); AP=np.empty_like(F)
for i in range(5):
    for j in range(4):
        z=Z[i,j]; p=P[i,j]; tp=np.bincount(g,weights=(z & (y==1))); fp=np.bincount(g,weights=(z & (y==0))); fn=np.bincount(g,weights=(~z & (y==1)))
        T=weights@tp; F[:,i,j]=2*T/(2*T+weights@fp+weights@fn)
        levels=np.unique(p[y==1]); L=len(levels); bins=np.searchsorted(levels,p,side='right')-1; keep=bins>=0; bins=L-1-bins
        total=np.zeros((G,L)); pos=np.zeros_like(total); np.add.at(total,(g[keep],bins[keep]),1); np.add.at(pos,(g[y==1],bins[y==1]),1)
        def weighted_ap(w):
            inc=w@pos; cumpos=np.cumsum(inc,axis=1); cumtotal=np.cumsum(w@total,axis=1); precision=np.divide(cumpos,cumtotal,out=np.zeros_like(cumpos),where=cumtotal>0); return (precision*inc).sum(axis=1)/cumpos[:,-1]
        assert abs(weighted_ap(np.ones((1,G)))[0]-M[i,j,1])<1e-12
        assert abs(weighted_ap(weights[:1])[0]-average_precision_score(y,p,sample_weight=weights[0,g]))<1e-12
        AP[:,i,j]=weighted_ap(weights)
    print('Bootstrap seed',seeds[i],'done',flush=True)
R['bootstrap']={}
for name,sl in [('whole',slice(0,N0)),('stratified',slice(N0,None))]:
    out=dict(valid=N0 if name=='whole' else N,excluded=N-N0 if name=='whole' else 0,contrasts={})
    for V,metric in [(F,'F1'),(AP,'AP')]:
        for j in range(1,4):
            dif=V[sl,:,0]-V[sl,:,j]; out['contrasts'][f'C1-C{j+1} {metric}']=dict(seed95=np.quantile(dif,[.025,.975],axis=0).T.tolist(),mean95=np.quantile(dif.mean(axis=1),[.025,.975]).tolist())
    R['bootstrap'][name]=out
outdir=args.out; outdir.mkdir(parents=True,exist_ok=True); (outdir/'analysis.json').write_text(json.dumps(R,indent=2)); print('FINAL_ANALYSIS_JSON',json.dumps(R),flush=True)