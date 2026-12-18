"""Render reviewer-relevant tables without conflating archived and fresh sets."""
import csv,json
from pathlib import Path
D=Path(__file__).resolve().parent/'executed'
arch=[r for r in csv.DictReader((D/'paired_statistics.csv').open()) if r['phase']=='gain' and r['spec']=='g32']
new=json.load((D/'fresh_training_progress.json').open())
s=['# Verified reviewer tables','', 'Differences in percentage points (standard minus alternative except where specified). 95% paired t CI, Holm within the two-comparison family. The fresh eight-seed extension is exploratory.','', '| Analysis set | Contrast | n | Mean difference | 95% CI | Paired dz | Holm t p | Exact Wilcoxon p | TOST p |','|---|---|---:|---:|---|---:|---:|---:|---:|']
for r in arch:s.append(f"| Archived | standard − {r['variant']} | {r['n']} | {float(r['mean_diff']):+.3f} | [{float(r['ci95_lower']):+.3f}, {float(r['ci95_upper']):+.3f}] | {float(r['dz']):+.3f} | {float(r['p_t_holm']):.6f} | {float(r['p_wilcoxon_exact']):.6f} | {float(r['p_tost']):.6f} |")
for r in new['comparisons']:
 if r['contrast'].startswith('gain32') and r['complete']:s.append(f"| Fresh | {r['contrast'].split(' standard')[0] and 'standard − '+r['contrast'].split('minus ')[1]} | {r['n']} | {r['mean_diff_pp']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['dz']:+.3f} | {r['holm_t_p']:.6f} | {r['p_wilcoxon_exact']:.6f} | {r['p_tost']:.6f} |")
s+=['','## Fresh active-cap arms (n=4, verified cap=3)','', '| Comparison | Difference (pp) | 95% CI | p paired t | p exact Wilcoxon | TOST p |','|---|---:|---|---:|---:|---:|']
for r in new['comparisons']:
 if r['contrast'].startswith('cap3') and r['complete']:s.append(f"| {r['contrast']} | {r['mean_diff_pp']:+.3f} | [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['p_t']:.6f} | {r['p_wilcoxon_exact']:.6f} | {r['p_tost']:.6f} |")
s+=['','The historical cap-labelled results are withdrawn as active-cap observations. A non-significant test is not evidence of equivalence.','', '## GPT-2 inference PPL: complete matched samples only','', '| Model | Run ID | Predicted tokens | Standard | Reciprocal | Temperature |','|---|---|---:|---:|---:|---:|']
g={}
for r in csv.DictReader((D/'gpt2_ppl_progress.csv').open()):
 if r['complete']=='True':g.setdefault((r['model'],r['run_id'],r['tokens']),{})[r['variant']]=float(r['ppl_on_completed_prefix'])
for (m,r,n),v in sorted(g.items()):
 if len(v)==3:s.append(f"| {m} | {r} | {n} | {v['standard']:.3f} | {v['dk']:.3f} | {v['temp']:.3f} |")
s+=['','Incomplete prefixes are excluded from this table. The eight-sequence pilot is distinct from the 160-sequence full runs.','', '## Stage-1 completed reconstruction', '', (D/'stage1_verified_report.md').read_text().split('\n',2)[2].strip(), '', 'The 12 local Stage-1 observations overlap the 75 remote reconstruction records; do not count them as independent seeds.']
(D/'reviewer_tables.md').write_text('\n'.join(s)+'\n')
