"""Summarise new, separate run file; do not mix archived and fresh records."""
from pathlib import Path
import csv,json,math
import numpy as np
from scipy import stats
from collections import defaultdict
D=Path(__file__).resolve().parent; O=D/'executed'; F=D/'fresh_runs'
p=F/'results.jsonl'
if not p.exists():raise SystemExit('No completed fresh training records')
rows=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
groups=defaultdict(dict)
for r in rows:
    phase='gain32_combined_fresh' if r['phase'] in ('gain','gain32x') else r['phase']
    k=(phase,r['variant']);seed=r['seed']
    if seed in groups[k]:raise ValueError(('duplicate',k,seed))
    groups[k][seed]=r
summary=[]
for (phase,v),g in sorted(groups.items()):
    vals=[r['test_acc']*100 for r in g.values()]
    summary.append({'phase':phase,'variant':v,'n':len(g),'seeds':sorted(g),'mean_accuracy_pct':float(np.mean(vals)),'sd_accuracy_pct':float(np.std(vals,ddof=1)) if len(vals)>1 else None,'softcaps':sorted(set(r.get('probe',{}).get('softcap',0) for r in g.values()))})
comparisons=[]
def pair(label,a,b,expected):
    a,b=groups[a],groups[b];seeds=sorted(set(a)&set(b));n=len(seeds)
    if n<2:return
    x=np.array([a[s]['test_acc']*100 for s in seeds]);y=np.array([b[s]['test_acc']*100 for s in seeds]);d=x-y;m=d.mean();sd=d.std(ddof=1);se=sd/math.sqrt(n)
    if se:
        ci=stats.t.ppf(.975,n-1)*se;pv=2*stats.t.sf(abs(m/se),n-1);dz=m/sd;p_tost=max(stats.t.sf((m+.5)/se,n-1),stats.t.cdf((m-.5)/se,n-1))
    else:ci=0;pv=1 if m==0 else None;dz=None;p_tost=None
    x_nonzero=d[np.abs(d)>1e-10]; ranks=np.rint(2*stats.rankdata(np.abs(x_nonzero))).astype(int)
    total=int(ranks.sum()); observed=int(ranks[x_nonzero>0].sum())
    dp=np.zeros(total+1,dtype=np.int64);dp[0]=1
    for rank in ranks:dp[rank:]+=dp[:-rank].copy()
    p_w=float(dp[np.abs(2*np.arange(total+1)-total)>=abs(2*observed-total)].sum()/2**len(ranks))
    half90=float(stats.t.ppf(.95,n-1)*se)
    p_lo=float(stats.t.sf((m+.5)/se,n-1)) if se else None
    p_hi=float(stats.t.cdf((m-.5)/se,n-1)) if se else None
    comparisons.append(dict(contrast=label,n=n,expected=expected,complete=n==expected,seeds=seeds,mean_diff_pp=float(m),dz=dz,ci95=[float(m-ci),float(m+ci)],p_t=pv,p_wilcoxon_exact=p_w,ci90=[float(m-half90),float(m+half90)],p_tost_lower=p_lo,p_tost_upper=p_hi,p_tost=p_tost,first_mean_pct=float(x.mean()),second_mean_pct=float(y.mean())))
for v in ('standard','dk'):
    pair(f'cap3 minus uncapped ({v})',('bridge',v),('gain32_combined_fresh',v),4)
pair('cap3 standard minus dk',('bridge','standard'),('bridge','dk'),4)
for ph,n in [('gain32_combined_fresh',8),('stage1recon',25)]:
    for v in ('dk','temp'):pair(ph+' standard minus '+v,(ph,'standard'),(ph,v),n)
for family in ['gain32_combined_fresh','stage1recon','cap3 minus uncapped']:
    rs=[r for r in comparisons if r['contrast'].startswith(family)]
    if len(rs)==2 and all(r['p_t'] is not None for r in rs):
        p=sorted(rs,key=lambda r:r['p_t']);p[0]['holm_t_p']=min(1,2*p[0]['p_t']);p[1]['holm_t_p']=max(p[0]['holm_t_p'],p[1]['p_t'])
# Also expose per-seed values plus archival-independent cap comparisons.
with (O/'fresh_per_seed.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=['phase','variant','seed','spec','test_acc','wall_s','softcap']);w.writeheader()
    for r in rows:w.writerow({k:r.get(k) for k in ['phase','variant','seed','spec','test_acc','wall_s']}|{'softcap':r.get('probe',{}).get('softcap')})
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
cap=[x for x in comparisons if x['complete'] and x['contrast'].startswith('cap3')]
if cap:
    fig,ax=plt.subplots(figsize=(7,3.8));ax.axvline(0,color='gray',lw=1)
    for i,r in enumerate(cap):
        v=r['mean_diff_pp'];ax.errorbar(v,i,xerr=[[v-r['ci95'][0]],[r['ci95'][1]-v]],fmt='o',color='#155c78',capsize=4)
    ax.set_yticks(range(len(cap)),[r['contrast'] for r in cap]);ax.set_xlabel('Accuracy difference (percentage points), 95% paired t CI');ax.set_title('Fresh active-cap experiments: 4 matched seeds');fig.tight_layout();fig.savefig(O/'fresh_softcap.svg');plt.close(fig)
out={'completed_records':len(rows),'summaries':summary,'comparisons':comparisons,'notes':'Only matched seed intersections shown for progress; incomplete contrasts not inferential conclusions. Gain32 extension exploratory. Stage1 fresh reconstruction not exact historical replication.'}
(O/'fresh_training_progress.json').write_text(json.dumps(out,indent=2,default=lambda x:float(x))+'\n');print(json.dumps(out,indent=2,default=lambda x:float(x)))
