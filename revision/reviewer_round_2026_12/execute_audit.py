"""Recompute archived paired data and perform independent numerical KL checks.
Run from any cwd. Existing input JSONL is never modified.
"""
import csv, hashlib, itertools, json, math, platform
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats, special
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'executed'
OUT.mkdir(exist_ok=True)
source=ROOT/'results/results.jsonl'
raw=source.read_bytes()
records=[json.loads(l) for l in raw.splitlines() if l.strip()]
groups=defaultdict(dict)
for r in records:
    key=(r['phase'],r['dataset'],r['dk'],r.get('spec',''),r.get('arm',''))
    if r['phase']=='abl': continue # non-identical arm IDs; separate estimand
    if r['phase']=='bridge': continue # provenance problem; inspect separately
    k=(r['variant'],r['seed'])
    if k in groups[key]: raise ValueError((key,k,'duplicate'))
    groups[key][k]=r
rows=[]; pairs=[]
def holm(ps):
    order=np.argsort(ps); out=np.empty(len(ps)); m=0.
    for i,j in enumerate(order):
        m=max(m,(len(ps)-i)*ps[j]);out[j]=min(m,1.)
    return out
for key,g in sorted(groups.items()):
    family=[]
    for variant in ('dk','temp'):
        a={s:r for (v,s),r in g.items() if v=='standard'}
        b={s:r for (v,s),r in g.items() if v==variant}
        if not a or not b: continue
        if set(a)!=set(b): raise ValueError((key,variant,'seed mismatch',set(a)^set(b)))
        seeds=sorted(a); metric='ppl' if 'ppl' in a[seeds[0]] else 'test_acc'
        aa=np.array([a[s][metric] for s in seeds]);bb=np.array([b[s][metric] for s in seeds])
        # Positive classification difference favours standard; negative PPL difference favours standard.
        d=(aa-bb)*(100 if metric=='test_acc' else 1)
        n=len(d);mu=float(d.mean());sd=float(d.std(ddof=1)); se=sd/math.sqrt(n)
        margin=.5 if metric=='test_acc' else .05*aa.mean()
        # Exact conditional sign-enumeration for signed-rank with ties (DP across ranks).
        x=d[np.abs(d)>1e-12]; ranks=np.rint(2*stats.rankdata(np.abs(x))).astype(int)
        total=int(ranks.sum()); observed=int(ranks[x>0].sum())
        dp=np.zeros(total+1,dtype=np.int64);dp[0]=1
        for rank in ranks: dp[rank:]+=dp[:-rank].copy()
        w_p=float(dp[np.abs(2*np.arange(total+1)-total)>=abs(2*observed-total)].sum()/2**len(ranks))
        if se:
            p=float(2*stats.t.sf(abs(mu/se),n-1));ci95=stats.t.ppf(.975,n-1)*se;ci90=stats.t.ppf(.95,n-1)*se
            plo=float(stats.t.sf((mu+margin)/se,n-1));phi=float(stats.t.cdf((mu-margin)/se,n-1));dz=mu/sd
        else:
            p=1. if mu==0 else None;ci95=ci90=0.;plo=phi=None;dz=None
        row=dict(zip(('phase','dataset','dk','spec','arm'),key),variant=variant,n=n,metric=metric,unit='percentage points' if metric=='test_acc' else 'PPL units',standard_mean=float(aa.mean()*(100 if metric=='test_acc' else 1)),alternative_mean=float(bb.mean()*(100 if metric=='test_acc' else 1)),mean_diff=mu,sd_diff=sd,dz=dz,ci95_lower=mu-ci95,ci95_upper=mu+ci95,ci90_lower=mu-ci90,ci90_upper=mu+ci90,p_t=p,p_wilcoxon_exact=w_p,margin=float(margin),tost_lower=plo,tost_upper=phi,p_tost=max(plo,phi) if plo is not None else None,equivalent=max(plo,phi)<.05 if plo is not None else None,seeds=seeds)
        family.append(row)
        for s,x,y,z in zip(seeds,aa,bb,d): pairs.append(dict(zip(('phase','dataset','dk','spec','arm'),key),variant=variant,seed=s,standard=float(x),alternative=float(y),difference=float(z),unit=row['unit']))
    for col in ('p_t','p_wilcoxon_exact','p_tost'):
        if family and all(r[col] is not None for r in family):
            for r,p in zip(family,holm([r[col] for r in family])):r[col+'_holm']=float(p)
    rows.extend(family)
def save_csv(name,rs):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
save_csv('paired_statistics.csv',rows);save_csv('paired_seed_values.csv',pairs)
cap=[]
for r in records:
    if r['phase']=='bridge' and r.get('spec','').startswith('cap3'):
        match=[x for x in records if x['phase']=='gain' and x.get('gain')==32 and x['variant']==r['variant'] and x['seed']==r['seed']]
        assert len(match)==1
        a=match[0]
        cap.append(dict(seed=r['seed'],variant=r['variant'],bridge_accuracy=r['test_acc'],gain_accuracy=a['test_acc'],accuracy_identical=r['test_acc']==a['test_acc'],recorded_softcap=r['probe']['softcap'],bridge_wall_s=r['wall_s'],gain_wall_s=a['wall_s']))
save_csv('softcap_provenance.csv',cap)
# Numerical calculations on generated logit rows: not model training.
rng=np.random.default_rng(20261218)
tr=[]
for dist in ('gaussian','skewed_lognormal','heavy_tail_t3'):
    z={'gaussian':lambda:rng.normal(size=(4096,64)),'skewed_lognormal':lambda:rng.lognormal(size=(4096,64)),'heavy_tail_t3':lambda:rng.standard_t(3,size=(4096,64))}[dist]()
    z=z-z.mean(axis=1,keepdims=True); z=z/z.std(axis=1,keepdims=True)
    for beta in (.0,.2,1.):
        lp=beta*z-special.logsumexp(beta*z,axis=1,keepdims=True);p=np.exp(lp)
        c=z-(p*z).sum(axis=1,keepdims=True)
        v=(p*c**2).sum(axis=1); k3=(p*c**3).sum(axis=1)
        for delta in (.1,.05,.025,.0125,-.05):
            lq=(beta+delta)*z-special.logsumexp((beta+delta)*z,axis=1,keepdims=True)
            kl=(p*(lp-lq)).sum(axis=1)
            q2=.5*delta**2*v; good=q2+delta**3*k3/6; bad=q2-delta**3*k3/6
            for i in range(len(z)):
                tr.append(dict(distribution=dist,row=i,beta=beta,delta=delta,exact_kl=float(kl[i]),variance_tilted=float(v[i]),kappa3_tilted=float(k3[i]),second=float(q2[i]),third_correct=float(good[i]),third_wrong=float(bad[i])))
# compressed raw output, plus group aggregates
import gzip
with gzip.open(OUT/'theory_rows.jsonl.gz','wt') as f:
    for r in tr:f.write(json.dumps(r)+'\n')
summary=[]
for key,g in itertools.groupby(tr,key=lambda x:(x['distribution'],x['beta'],x['delta'])):
    a=list(g)
    summary.append(dict(distribution=key[0],beta=key[1],delta=key[2],n=len(a),mean_kl=float(np.mean([r['exact_kl'] for r in a])),mae_second=float(np.mean([abs(r['exact_kl']-r['second']) for r in a])),mae_correct=float(np.mean([abs(r['exact_kl']-r['third_correct']) for r in a])),mae_wrong=float(np.mean([abs(r['exact_kl']-r['third_wrong']) for r in a]))))
save_csv('theory_summary.csv',summary)
# independent cap/shift mechanism check for fixed synthetic raw logits
z=np.array([[-8.,-1.,0.,4.,13.],[0.,1.,2.,3.,4.]])
capz=3*np.tanh(z/3)
p=lambda x:np.exp(x-special.logsumexp(x,axis=-1,keepdims=True))
assert np.max(np.abs(p(z)-p(capz)))>0.01
assert np.max(np.abs(p(z)-p(z+100)))<1e-12
report={'source_sha256':hashlib.sha256(raw).hexdigest(),'record_count':len(records),'comparisons':len(rows),'cap_records':len(cap),'cap_all_match_and_disabled':all(r['accuracy_identical'] and r['recorded_softcap']==0 for r in cap),'theory_row_evaluations':len(tr),'synthetic_cap_max_attention_difference':float(np.max(np.abs(p(z)-p(capz)))),'causal_entropy_ceilings':{str(n):math.lgamma(n+1)/n for n in (64,128)},'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},'limitations':'Archived observational reanalysis, synthetic mathematical checks; no newly trained models. Per-family Holm across the two divisor comparisons, not across all exploratory families. PPL margin 5% of observed standard mean (historical convention); negative PPL difference favours standard.'}
(OUT/'audit_summary.json').write_text(json.dumps(report,indent=2)+'\n')
gain=[r for r in rows if r['phase']=='gain' and r['spec']=='g32']
fig,ax=plt.subplots(figsize=(6,3.4));ax.axvline(0,color='gray',lw=1)
for i,r in enumerate(gain):ax.errorbar(r['mean_diff'],i,xerr=[[r['mean_diff']-r['ci95_lower']],[r['ci95_upper']-r['mean_diff']]],fmt='o',capsize=4,color='#175b79')
ax.set_yticks(range(len(gain)),[f"Standard − {r['variant']}" for r in gain]);ax.set_xlabel('Accuracy difference (percentage points), 95% paired t CI');ax.set_title('Archived gain 32: four matched seeds (exploratory)');fig.tight_layout();fig.savefig(OUT/'gain32_archived.svg');plt.close(fig)
fig,ax=plt.subplots(figsize=(6,3.6)); subset=[r for r in summary if r['distribution']=='skewed_lognormal' and r['beta']==.2 and r['delta']>0]
for key,label in [('mae_second','Second order'),('mae_correct','Correct cubic sign'),('mae_wrong','Wrong cubic sign')]:ax.loglog([r['delta'] for r in subset],[r[key] for r in subset],marker='o',label=label)
ax.set(xlabel='Positive inverse-temperature increment',ylabel='Mean absolute KL error',title='Synthetic skewed logit rows (4,096 per point)');ax.legend();fig.tight_layout();fig.savefig(OUT/'cubic_validation.svg');plt.close(fig)
print(json.dumps(report,indent=2));print(json.dumps(gain,indent=2))
