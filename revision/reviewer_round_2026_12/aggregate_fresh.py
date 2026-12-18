"""Aggregate only completed JSONL records; diagnostic samples and PPL completion separate."""
from pathlib import Path
import json,math,csv
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
F=D/'fresh_runs'; O=D/'executed'
models=[]; layers=[]
for p in sorted(F.glob('*_batches.jsonl')):
    data=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if not data: continue
    setup=data[0]; name=setup['model']; run_id=p.stem; acc=defaultdict(list); byvariant=defaultdict(list)
    for r in data[1:]:
        byvariant[r['variant']].append(r)
        for l in r['layers']:acc[l['layer']].append(l)
    for li, ls in sorted(acc.items()):
        s=lambda k:sum(l[k] for l in ls)
        n=s('query_rows'); k=s('valid_entries')
        layers.append({'model':name,'run_id':run_id,'layer':li,'rows':n,'diagnostic_sequences':n//(128*(12 if name=='gpt2' else 16)),'sigma_within_row':math.sqrt(s('sum_row_variance')/n),'sigma_pooled_valid':math.sqrt(max(0,s('raw_square_sum')/k-(s('raw_sum')/k)**2)),'H_standard':sum(l['entropy_sum']['standard'] for l in ls)/n,'H_dk':sum(l['entropy_sum']['dk'] for l in ls)/n,'H_temp':sum(l['entropy_sum']['temp'] for l in ls)/n,'KL_std_dk':sum(l['kl_sum']['dk'] for l in ls)/n,'KL_std_temp':sum(l['kl_sum']['temp'] for l in ls)/n})
    for v,rs in byvariant.items():
        n=sum(x['tokens'] for x in rs); models.append({'model':name,'run_id':run_id,'variant':v,'tokens':n,'requested_tokens':setup['nseq']*127,'complete':n==setup['nseq']*127,'ppl_on_completed_prefix':math.exp(sum(x['nll_sum'] for x in rs)/n),'intervention_max_logit_difference':setup['intervention_max_logit_difference']})
def save(p,rs):
    if not rs:return
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
save(O/'gpt2_within_row_layers.csv',layers);save(O/'gpt2_ppl_progress.csv',models)
if layers:
    fig,ax=plt.subplots(figsize=(7,4))
    for name in sorted(set(l['run_id'] for l in layers)):
        z=[l for l in layers if l['run_id']==name]
        for k,lab,style in [('sigma_within_row','within-row','-'),('sigma_pooled_valid','pooled valid','--')]:ax.plot([l['layer'] for l in z],[l[k] for l in z],style,label=f'{name}: {lab}')
    ax.set(xlabel='Layer',ylabel='Raw logit dispersion',title='Pretrained GPT-2 baseline: completed diagnostic sequences');ax.legend();fig.tight_layout();fig.savefig(O/'gpt2_diagnostic.svg');plt.close(fig)
    for name in sorted(set(l['run_id'] for l in layers)):
        z=[l for l in layers if l['run_id']==name];print(name,'layers',len(z),'sequences',z[0]['diagnostic_sequences'],'mean layer sigma_wr',np.mean([l['sigma_within_row'] for l in z]),'mean layer pooled',np.mean([l['sigma_pooled_valid'] for l in z]),'mean KL',np.mean([l['KL_std_dk'] for l in z]))
print(json.dumps(models,indent=2))
