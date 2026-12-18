"""Validate complete shards and compute matched comparisons. No historical substitution."""
import argparse, hashlib, json, math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import stats
from plan import jobs, SCHEDULE
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def key(r):return (r['phase'],r['dataset'],r['variant'],r['dk'],r['seed'],r['spec'])

def wilcoxon_exact(d):
    d=np.array(d);d=d[d!=0]
    if not len(d):return 1.
    ranks=np.rint(2*stats.rankdata(abs(d))).astype(int);total=int(ranks.sum());obs=int(ranks[d>0].sum())
    dp=np.zeros(total+1,dtype=np.int64);dp[0]=1
    for r in ranks:dp[r:]+=dp[:-r].copy()
    return float(dp[np.abs(2*np.arange(total+1)-total)>=abs(2*obs-total)].sum()/2**len(d))
def paired(s,t,denominator=None,margin=.5):
    s,t=np.array(s),np.array(t)
    if denominator:
        sc=np.rint(s*denominator);tc=np.rint(t*denominator)
        assert np.allclose(s,sc/denominator) and np.allclose(t,tc/denominator)
        diff=sc-tc;d=100*diff/denominator;s=s*100;t=t*100
    else: d=s-t;diff=d
    n=len(d);m=float(d.mean());sd=float(d.std(ddof=1));se=sd/math.sqrt(n)
    if not se:
        pt=dz=lo=hi=None;ci95=ci90=None
    else:
        pt=float(2*stats.t.sf(abs(m/se),n-1));dz=m/sd
        ci95=[m-stats.t.ppf(.975,n-1)*se,m+stats.t.ppf(.975,n-1)*se]
        ci90=[m-stats.t.ppf(.95,n-1)*se,m+stats.t.ppf(.95,n-1)*se]
        lo=float(stats.t.sf((m+margin)/se,n-1));hi=float(stats.t.cdf((m-margin)/se,n-1))
    return {'n':n,'standard_mean':float(s.mean()),'alternative_mean':float(t.mean()),'standard_sd':float(s.std(ddof=1)),'alternative_sd':float(t.std(ddof=1)),'mean_difference':m,'dz':dz,'ci95':ci95,'ci90':ci90,'p_t':pt,'p_wilcoxon_exact':wilcoxon_exact(diff),'margin':margin,'p_tost_lower':lo,'p_tost_upper':hi,'p_tost':max(lo,hi) if lo is not None else None,'paired_values':d.tolist()}
def holm(rs):
    for field in ('p_t','p_wilcoxon_exact','p_tost'):
        last=0
        for i,r in enumerate(sorted(rs,key=lambda r:r[field] if r[field] is not None else 1.)):
            if r[field] is None:r[field+'_holm']=None;continue
            last=max(last,min(1.,(len(rs)-i)*r[field]));r[field+'_holm']=last
def main():
    ap=argparse.ArgumentParser();ap.add_argument('artifacts',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--scope',choices=('full','targeted'),required=True);a=ap.parse_args()
    groups=list(SCHEDULE) if a.scope=='full' else ['sst2','regime']
    expected={(g,s) for g in groups for s in SCHEDULE[g]};found={};records=[]
    for f in sorted(a.artifacts.rglob('complete.json')):
        d=f.parent;c=read(d/'configuration.json');k=(c['dataset'],c['seed'])
        assert k in expected and k not in found
        m=read(f)
        for field,n in [('results_sha256','results.jsonl'),('initialization_sha256','initialization.json'),('config_sha256','configuration.json'),('epoch_order_sha256','epoch_order_sha256.json')]: assert m[field]==sha(d/n)
        rr=[json.loads(l) for l in (d/'results.jsonl').read_text().splitlines()]
        assert len(rr)==m['records']==len(jobs(*k))
        assert set(map(key,rr))==set(jobs(*k))
        h=read(d/'data_manifest.json')
        found[k]={'configuration':c,'data_manifest':h,'sha256':m}
        records.extend(rr)
    assert set(found)==expected, f'Missing complete shards: {sorted(expected-set(found))}'
    assert len(set(map(key,records)))==len(records)
    assert len({v['configuration']['git_sha'] for v in found.values()})==1
    for group in groups:assert len({json.dumps(v['data_manifest'],sort_keys=True) for k,v in found.items() if k[0]==group})==1
    # Cross-seed raw and paired tables, one family per endpoint or protocol.
    buckets=defaultdict(dict)
    for r in records:
        spec='qk' if r['phase']=='bridge' else r['spec']
        for metric,den,margin in [('test_acc',436 if r['phase']=='sst2ind' else 4000,.5),('testB_acc',436,.5),('ppl',None,1.)]:
            if metric in r:buckets[(r['phase'],spec,metric,den,margin)][(r['seed'],r['variant'])]=r[metric]
    results=[]
    for (phase,spec,metric,den,margin),values in sorted(buckets.items()):
        seeds=sorted({s for s,v in values})
        assert len(values)==len(seeds)*3
        group=[]
        for v in ('dk','temp'):
            result=paired([values[s,'standard'] for s in seeds],[values[s,v] for s in seeds],den,margin)
            group.append({'phase':phase,'spec':spec,'endpoint':metric,'variant':v,'seeds':seeds,'units':'percentage points' if den else 'perplexity units',**result})
        holm(group);results.extend(group)
    # Gain sweep cross-configuration family across only new gains; combining
    # gain32 requires separately validating its prior raw provenance.
    gain=[r.copy() for r in results if r['phase']=='gain'];holm(gain)
    out={'status':'fresh replacement programme; not historical recovery','scope':a.scope,'records':records,'shards':[v for k,v in sorted(found.items())],'comparisons':results,'fresh_gain_10_comparison_family':gain}
    a.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
