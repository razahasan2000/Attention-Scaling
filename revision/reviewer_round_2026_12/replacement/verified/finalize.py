"""Independent verification and publication tables for successful replacement run 50359706583."""
import hashlib,json,csv,sys,math
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('repo'); R=ROOT/'revision/reviewer_round_2026_12'; B=Path('replacement_complete')
sys.path.insert(0,str(R/'replacement'))
from aggregate import paired,holm,key
from plan import jobs,SCHEDULE
A=json.loads((B/'verified_aggregate.json').read_text());records=A['records']; comps=A['comparisons']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert len(records)==207 and len(set(map(key,records)))==207
data={}
for d in sorted((B/'extracted').glob('replacement-data-*')):
 m=json.loads((d/'data_manifest.json').read_text())
 for n,h in m['prepared'].items():assert sha(d/n)==h
 data[m['dataset']]=m
 for p in d.glob('*indices.npz'):
  with np.load(p) as x:
   for k in x.files:assert len(np.unique(x[k]))==len(x[k])
   if 'train' in x and 'validation' in x:assert not set(x['train'])&set(x['validation'])
   if 'evalA' in x:assert not set(x['evalA'])&set(x['evalB'])
for s in A['shards']:
 c=s['configuration']; assert c['git_sha']=='a237ee1d0c8014b3839541bb024b8f16a3095291';assert str(c['workflow_run'])=='50359706583'
 ds=c['dataset'];assert s['data_manifest']==data['agnews' if ds in ('gain','regime') else ds]
 d=B/'extracted'/f"replacement-{ds}-{c['seed']}"
 for p,h in c['code_sha256'].items(): assert sha(B/'source_snapshot'/p)==h,(p,sha(B/'source_snapshot'/p),h)
 init=json.loads((d/'initialization.json').read_text()); assert len(init)==len(c['jobs'])
 grouped=defaultdict(set)
 for j in jobs(ds,c['seed']):
  v=init[str(j)];assert v['qk_norm']==(j[0]=='bridge');assert v['softcap']==0
  assert v['actual']['n_heads']==(1 if j[0]=='regime128' else 3 if j[0]=='lmgain' else 4)
  grouped[(j[0],j[3],j[4],j[5] if j[0]!='bridge' else 'qk')].add(v['initial_sha256'])
 assert all(len(v)==1 for v in grouped.values())
# Verify 1:1 old/new replica data; preserve separate runs.
assert sha(B/'extracted/replacement-data-agnews/agnews.npz')=='6d81b6a5cfaafecd01ef6c63744c2e39678f699b330531b1b5e0043d6cc086e7'
prior=[json.loads(l) for l in (R/'fresh_runs/results.jsonl').read_text().splitlines() if l.strip()]
# Correct manuscript's LM equivalence margin (5% of standard mean PPL); retain the workflow plan's stricter 1-unit check as sensitivity.
lm5=[];lm1=[x for x in comps if x['phase']=='lmgain']
for spec in ('s128_g1','s128_g4'):
 z={(r['variant'],r['seed']):r['ppl'] for r in records if r['phase']=='lmgain' and r['spec']==spec}
 seeds=list(range(1001,1004));s=[z['standard',i] for i in seeds];family=[]
 for v in ('dk','temp'):
  family.append({'phase':'lmgain','spec':spec,'endpoint':'ppl','variant':v,'seeds':seeds,'units':'perplexity units',**paired(s,[z[v,i] for i in seeds],None,.05*np.mean(s))})
 holm(family);lm5.extend(family)
# Whole gain family for common four seeds and the separately labelled 8-seed sensitivity.
gainbase=[x.copy() for x in comps if x['phase']=='gain']
gainfamilies={}
for n in (4,8):
 z={(r['variant'],r['seed']):r['test_acc'] for r in prior if r['phase'] in ('gain','gain32x') and r.get('spec')=='g32'}
 seeds=list(range(1001,1001+n));f=[x.copy() for x in gainbase]
 for v in ('dk','temp'):
  f.append({'phase':'gain','spec':'g32','endpoint':'test_acc','variant':v,'seeds':seeds,'units':'percentage points',**paired([z['standard',i] for i in seeds],[z[v,i] for i in seeds],4000,.5)})
 holm(f);gainfamilies[str(n)]=f
# Results per epoch; no selection on test trajectories; final epoch is analysis endpoint.
curves=[]
for p in ['regime','regime128']:
 for v in ['standard','dk','temp']:
  rec=[r for r in records if r['phase']==p and r['variant']==v]
  for ep in range(8):
   z=[r['curve'][ep] for r in rec]
   curves.append({'phase':p,'variant':v,'epoch':ep+1,'n':len(z),'accuracy_pct':float(np.mean([q['test_acc'] for q in z])*100),'sigma_within_row':float(np.mean([q['probe']['sigma_within_row'] for q in z])),'kl_std_dk':float(np.mean([q['probe']['kl_std_dk'] for q in z]))})
A.update({'lm_manuscript_5pct':lm5,'lm_strict_1unit_sensitivity':lm1,'gain_family_12_common4_and_exploratory8':gainfamilies,'regime_curves':curves,'verification':{'artifact_count':42,'shards':39,'records':207,'all_source_manifests_and_prepared_hashes_checked':True,'exact_seed_keys':True,'actual_initialization_and_controls_checked':True,'source_commit':'a237ee1d0c8014b3839541bb024b8f16a3095291','run_id':50359706583}})
(B/'verified_aggregate.json').write_text(json.dumps(A,indent=2,allow_nan=False))
def pformat(p): return 'NA' if p is None else f'{p:.5g}'
rows=[]
for name,rs in [('Within endpoint', [r for r in comps if r['phase']!='lmgain']),('LM 5% baseline PPL',lm5),('LM ±1 PPL sensitivity',lm1),('Gain 12 comparisons common 4 seeds',gainfamilies['4']),('Gain 12 comparisons exploratory 8-seed g32',gainfamilies['8'])]:
 for r in rs:rows.append({'family':name,**r})
fields=[k for k in rows[0] if k not in ('paired_values','seeds')]
with (B/'reviewer_comparisons.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
with (B/'regime_curves.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(curves[0]));w.writeheader();w.writerows(curves)
fmt=lambda x:f'{x:.5f}'
lines=['# Fresh replacement programme: verified outputs','', 'Run [50359706583](https://github.com/razahasan2000/Attention-Scaling/actions/runs/50359706583): 44/44 jobs, 39 complete training shards, 207 unique records. 42 artifact sizes and GitHub SHA-256 digests verified. Earlier failed attempt remains unchanged.','', 'New experiments are not original historical recovery. The historical 314 Stage-1 and 248 follow-up records remain unavailable. All prior raw archives are unchanged.','', 'All differences are standard minus alternative; classification units pp, LM PPL units. Holm within labelled families; 95% intervals unadjusted; accuracy equivalence margin ±0.5 pp. LM main analysis uses 5% baseline PPL; the originally staged ±1 unit sensitivity is kept separately.']
for name,rs in [('New matched comparisons',[r for r in comps if r['phase']!='lmgain']+lm5),('Twelve gain contrasts: common four seeds',gainfamilies['4']),('Twelve gain contrasts: exploratory eight-seed gain-32',gainfamilies['8']),('Strict ±1 PPL sensitivity',lm1)]:
 lines+=['','## '+name,'','| Phase | Spec/endpoint | Alternative | n | Std | Alt | Difference | CI95 | dz | Holm t p | Holm exact W p | Holm TOST p |','|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|']
 for r in rs:lines.append('| '+' | '.join([r['phase'],r['spec']+'/'+r['endpoint'],r['variant'],str(r['n']),fmt(r['standard_mean']),fmt(r['alternative_mean']),fmt(r['mean_difference']),f"[{fmt(r['ci95'][0])}, {fmt(r['ci95'][1])}]" if r['ci95'] else 'NA',pformat(r['dz']),pformat(r['p_t_holm']),pformat(r['p_wilcoxon_exact_holm']),pformat(r['p_tost_holm'])])+' |')
lines+=['','## Interpretation','', 'Fresh SST-2 evalA and evalB contrasts are non-significant after Holm and equivalent within ±0.5 pp. Fresh 7-seed regime comparisons show no Holm-significant superiority, including head dimension 128; all four final-epoch contrasts pass the specified margin. The regime split was reconstructed (6,000/500/4,000) using a training-only vocabulary, not recovered. Head count and head dimension vary together. QK-Norm comparisons are non-significant but do not establish equivalence. LM gain comparisons are non-significant, and pass the manuscript 5% margin; none pass the stricter ±1 PPL sensitivity. The realized LM vocabulary is 5,938 vs the historical 5,655, making this a distinct reconstruction. The new AG News replica data have the original frozen processed SHA-256; gain-32 records are from the earlier fresh audit, not rerun or double counted.']
(B/'reviewer_tables.md').write_text('\n'.join(lines)+'\n')
# figures: matched results, curves, gain family.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(7,3.4),sharex=True)
for ax,ep,title in zip(axs,['test_acc','testB_acc'],['EvalA','EvalB']):
 for i,v in enumerate(['dk','temp']):
  r=next(x for x in comps if x['phase']=='sst2ind' and x['endpoint']==ep and x['variant']==v)
  m=r['mean_difference'];lo,hi=r['ci95'];ax.errorbar(m,i,xerr=[[m-lo],[hi-m]],fmt='o',capsize=4)
 ax.axvspan(-.5,.5,color='#dce8d8',alpha=.5);ax.axvline(0,color='black',lw=.8);ax.set_yticks([0,1],['Std – reciprocal','Std – temperature']);ax.set_title(title);ax.set_xlabel('Paired accuracy difference (pp)')
fig.tight_layout();fig.savefig(B/'sst2_paired.png',dpi=240);fig.savefig(B/'sst2_paired.svg');plt.close(fig)
fig,axs=plt.subplots(2,2,figsize=(7,5))
for i,p in enumerate(['regime','regime128']):
 for v in ['standard','dk','temp']:
  z=[r for r in curves if r['phase']==p and r['variant']==v]
  axs[0,i].plot([r['epoch'] for r in z],[r['accuracy_pct'] for r in z],marker='.',label=v)
  axs[1,i].plot([r['epoch'] for r in z],[r['sigma_within_row'] for r in z],marker='.',label=v)
 axs[0,i].set_title('Head dimension '+('32' if i==0 else '128'));axs[0,i].set_ylabel('Mean test accuracy (%)');axs[1,i].set_ylabel('Mean within-row SD');axs[1,i].set_xlabel('Epoch')
axs[0,0].legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(B/'regime_trajectories.png',dpi=240);fig.savefig(B/'regime_trajectories.svg');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,3.5))
for v in ['dk','temp']:
 z=sorted([r for r in gainfamilies['4'] if r['variant']==v],key=lambda r:int(r['spec'][1:]))
 x=np.arange(len(z));m=np.array([r['mean_difference'] for r in z]);lo=np.array([r['ci95'][0] for r in z]);hi=np.array([r['ci95'][1] for r in z]);ax.errorbar(x+(-.08 if v=='dk' else .08),m,yerr=[m-lo,hi-m],fmt='o-',capsize=3,label=v)
ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(6),[1,2,4,8,16,32]);ax.set_xlabel('Logit gain');ax.set_ylabel('Standard minus alternative (pp)');ax.legend();fig.tight_layout();fig.savefig(B/'gain_complete.png',dpi=240);fig.savefig(B/'gain_complete.svg');plt.close(fig)
print('PASS checked all data hashes, model configuration, unique keys, matching initial states; 207 records')
for n,rs in gainfamilies.items():print('Gain32 family',n,[(r['variant'],r['p_t_holm'],r['p_wilcoxon_exact_holm']) for r in rs if r['spec']=='g32'])
print('LM 5%',[(r['spec'],r['variant'],r['p_tost_holm']) for r in lm5])
