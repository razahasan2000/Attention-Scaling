"""Fail-closed aggregation of all 25 Stage-1 Action artifacts.
Download all artifacts into one directory, then:
python revision/reviewer_round_2026_12/aggregate_stage1_shards.py <directory> <output.json>
"""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
from scipy import stats
ap=argparse.ArgumentParser();ap.add_argument('artifacts',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args()
records=[];provenance=[]
for f in sorted(a.artifacts.rglob('results.jsonl')):
    cfg=f.with_name('configuration.json');idx=f.with_name('indices.npz')
    if not cfg.exists() or not idx.exists():raise ValueError(f'Missing provenance: {f}')
    c=json.loads(cfg.read_text());r=[json.loads(s) for s in f.read_text().splitlines() if s.strip()]
    assert len(r)==3 and {x['seed'] for x in r}=={c['seed']} and {x['variant'] for x in r}=={'standard','dk','temp'},f
    assert len(set(c['initial_state_sha256'].values()))==1
    assert all(x['phase']=='stage1recon' and x['dk']==32 and x['vocab']==15471 for x in r)
    with np.load(idx) as indices:
        assert len(indices['train'])==10000 and len(indices['validation'])==2000 and len(indices['test'])==7600
        assert not set(indices['train'])&set(indices['validation'])
    provenance.append(c|{'results_sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
    records.extend(r)
assert len(records)==75 and len(provenance)==25
assert {c['seed'] for c in provenance}==set(range(1001,1026))
assert len({c['processed_sha256'] for c in provenance})==1
seeds=range(1001,1026); by={(r['variant'],r['seed']):r['test_acc']*100 for r in records}
assert len(by)==75
res=[]
for v in ('dk','temp'):
    s=np.array([by['standard',i] for i in seeds]);t=np.array([by[v,i] for i in seeds]);d=s-t;n=len(d);m=float(d.mean());sd=float(d.std(ddof=1));se=sd/math.sqrt(n)
    if se==0: raise ValueError('degenerate paired variation; inspect exact outcomes')
    ci=lambda alpha:[float(m-stats.t.ppf(1-alpha/2,n-1)*se),float(m+stats.t.ppf(1-alpha/2,n-1)*se)]
    counts=np.rint(d*76).astype(int);assert np.allclose(d,counts/76,atol=1e-10);x=counts[counts!=0];rank=np.rint(2*stats.rankdata(np.abs(x))).astype(int);total=int(rank.sum());obs=int(rank[x>0].sum());dp=np.zeros(total+1,dtype=np.int64);dp[0]=1
    for k in rank:dp[k:]+=dp[:-k].copy()
    pw=float(dp[np.abs(2*np.arange(total+1)-total)>=abs(2*obs-total)].sum()/2**len(rank))
    plo=float(stats.t.sf((m+.5)/se,n-1));phi=float(stats.t.cdf((m-.5)/se,n-1))
    res.append({'variant':v,'n':n,'standard_mean_pct':float(s.mean()),'alternative_mean_pct':float(t.mean()),'mean_diff_pp':m,'dz':m/sd,'ci95':ci(.05),'ci90':ci(.1),'p_t':float(2*stats.t.sf(abs(m/se),n-1)),'p_wilcoxon_exact':pw,'p_tost_lower':plo,'p_tost_upper':phi,'p_tost':max(plo,phi),'seeds':list(seeds),'paired_differences_pp':d.tolist()})
for field in ['p_t','p_wilcoxon_exact','p_tost']:
    sort=sorted(res,key=lambda r:r[field]);sort[0][field+'_holm']=min(1,2*sort[0][field]);sort[1][field+'_holm']=max(sort[0][field+'_holm'],sort[1][field])
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps({'status':'75 completed fresh reconstructions; not original historical checkpoint recovery','comparisons':res,'provenance':provenance,'raw_records':records},indent=2)+'\n')
