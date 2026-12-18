"""Correctly distinguish 12-contrast original gain family and exploratory
sensitivity replacing its g32 entries with fresh eight-seed estimates."""
from pathlib import Path
import csv,json
D=Path(__file__).resolve().parent/'executed'
raw=[r for r in csv.DictReader((D/'paired_statistics.csv').open()) if r['phase']=='gain']; assert len(raw)==12
fresh=json.load((D/'fresh_training_progress.json').open())
f=[r for r in fresh['comparisons'] if r['contrast'].startswith('gain32') and r['complete']]
assert len(f)==2
rows=[]
for label in ('archived_4seed_all_gains','exploratory_8seed_g32_other_gains_archived'):
    a=[]
    for r in raw:
        if label.startswith('exploratory') and r['spec']=='g32':
            v=next(x for x in f if x['contrast'].endswith('minus '+r['variant']))
            a.append({'analysis':label,'gain':32,'variant':r['variant'],'n':8,'p_raw':v['p_t'],'dz':v['dz'],'mean_diff_pp':v['mean_diff_pp']})
        else:a.append({'analysis':label,'gain':int(r['spec'][1:]),'variant':r['variant'],'n':int(r['n']),'p_raw':float(r['p_t']),'dz':float(r['dz']),'mean_diff_pp':float(r['mean_diff'])})
    running=0.
    for rank,r in enumerate(sorted(a,key=lambda x:x['p_raw'])):
        running=max(running,(12-rank)*r['p_raw']);r['p_holm_12']=min(1.,running)
    rows.extend(sorted(a,key=lambda x:(x['gain'],x['variant'])))
with (D/'gain_sweep_holm12.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for r in rows:
    if r['gain']==32:print(r)
