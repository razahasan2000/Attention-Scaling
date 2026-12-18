"""Read-only release check. No training, network, or modification of original records."""
from pathlib import Path
import csv, hashlib, json, zipfile, tempfile, subprocess, sys, math
D=Path(__file__).resolve().parent
ROOT=D.parent.parent
E=D/'executed'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def require(b,m):
    if not b:raise RuntimeError(m)
require(sha(ROOT/'results/results.jsonl')=='614c170d43df79829a15ed3b8590ecaf081f9fac889a82b415d5410b045c03b1','Original raw archive differs')
original=[json.loads(x) for x in (ROOT/'results/results.jsonl').read_text().splitlines() if x.strip()]
require(len(original)==467,'Original count')
manifest=list(csv.DictReader((E/'stage1_raw_manifest.csv').open()))
require(len(manifest)==25 and {int(r['seed']) for r in manifest}==set(range(1001,1026)),'Manifest seed set')
with tempfile.TemporaryDirectory() as td:
    td=Path(td)
    for row in manifest:
        z=D/'remote_shards'/row['artifact']
        require(z.stat().st_size==int(row['bytes']) and sha(z)==row['sha256'],f'Artifact mismatch: {z.name}')
        with zipfile.ZipFile(z) as f:
            require(f.testzip() is None,f'CRC failure {z.name}')
            require(set(f.namelist())=={'configuration.json','indices.npz','results.jsonl'},f'Unexpected artifact files: {z.name}')
            f.extractall(td/z.stem)
    out=td/'aggregate.json'
    subprocess.run([sys.executable,str(D/'aggregate_stage1_shards.py'),str(td),str(out)],check=True)
    actual=json.loads(out.read_text());expected=json.loads((E/'stage1_full_25seed.json').read_text())
    require(actual['raw_records']==expected['raw_records'],'Raw aggregate mismatch')
    require(actual['provenance']==expected['provenance'],'Provenance mismatch')
    require(len(actual['raw_records'])==75,'Fresh reconstruction count')
    for new,old in zip(actual['comparisons'],expected['comparisons']):
        for k,v in new.items():
            if isinstance(v,(int,float)):require(math.isclose(v,old[k],rel_tol=1e-9,abs_tol=1e-12),f'Statistic mismatch {new["variant"]} {k}')
            elif isinstance(v,list):require(len(v)==len(old[k]) and all(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-12) for a,b in zip(v,old[k])),f'Array mismatch {k}')
            else:require(v==old[k],f'Field mismatch {k}')
fresh=[json.loads(x) for x in (D/'fresh_runs/results.jsonl').read_text().splitlines() if x.strip()]
gain=[r for r in fresh if r['phase'] in ('gain','gain32x')]
cap=[r for r in fresh if r['phase']=='bridge']
require(len(gain)==24 and len({(r['seed'],r['variant']) for r in gain})==24,'Gain seed/variant count')
require(len(cap)==8 and all(r['probe']['softcap']==3 for r in cap),'Active-cap count/activation')
require(len({(r['seed'],r['variant']) for r in cap})==8,'Cap seed/variant uniqueness')
print('PASS original immutable 467 records; 25 ZIP checksums and CRCs; 75 matched records and paired-statistic recomputation; 24 fresh gain and 8 independent verified active-cap observations.')
