"""Recreate the per-seed metric dot plot from the aggregate analysis JSON."""
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('--analysis',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
if a.out.exists(): raise FileExistsError(a.out)
rows=json.loads(a.analysis.read_text())['rows']
fig,ax=plt.subplots(1,2,figsize=(8.5,3.4),layout='constrained')
for panel,metric,label in zip(ax,['f1','ap'],['F1 at threshold 0.5','Average precision']):
    for seed,marker in zip(range(42,47),['o','s','^','D','v']):
        subset=[r for r in rows if r['seed']==seed]; subset.sort(key=lambda r:r['condition'])
        panel.plot([r['condition'] for r in subset],[r[metric] for r in subset],marker=marker,linestyle='none',label=str(seed))
    panel.set_ylabel(label); panel.grid(axis='y',alpha=.25); panel.ticklabel_format(axis='y',style='plain',useOffset=False)
ax[1].legend(title='Seed',loc='best',fontsize=8)
fig.savefig(a.out,dpi=250,bbox_inches='tight')
