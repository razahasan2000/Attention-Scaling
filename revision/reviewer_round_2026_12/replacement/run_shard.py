"""Execute one predeclared dataset/seed shard; archive every actual run."""
import argparse, hashlib, json, os, sys, subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
from plan import jobs

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False))

def model_controls(model):
    """Inspect the actual Block flags and instantiated normalizers, not Attention."""
    blocks=list(model.layers)
    assert blocks
    qk=[bool(b.qk_norm) for b in blocks]
    assert all(flag == (hasattr(b,'qnorm') and hasattr(b,'knorm')) for flag,b in zip(qk,blocks))
    cap=[float(b.attn.softcap) for b in blocks]
    assert len(set(qk))==len(set(cap))==1
    return {'qk_norm':qk[0],'softcap':cap[0]}

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    plan=jobs(a.dataset,a.seed); data=BASE/'prepared'/({'gain':'agnews','regime':'agnews'}.get(a.dataset,a.dataset))
    out=BASE/'shards'/f'{a.dataset}-{a.seed}';out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((data/'data_manifest.json').read_text())
    for n,h in manifest['prepared'].items():assert sha(data/n)==h
    os.environ.update(AS_LIVE_ROOT=str(ROOT),AS_PROC=str(data),AS_RESULTS=str(out))
    sys.path[:0]=[str(ROOT/'revision/code'),str(ROOT/'scripts/experiments')]
    import common as C
    import runner_v2 as R
    import torch
    C.set_threads()
    dump(out/'data_manifest.json',manifest)
    code={str(f.relative_to(ROOT)):sha(f) for f in [ROOT/'scripts/experiments/common.py',ROOT/'revision/code/runner_v2.py',ROOT/'revision/code/diag_v2.py',BASE/'run_shard.py',BASE/'plan.py',BASE/'prepare.py']}
    params={'dataset':a.dataset,'seed':a.seed,'jobs':plan,'code_sha256':code,'git_sha':os.environ.get('GITHUB_SHA','local'),'workflow_run':os.environ.get('GITHUB_RUN_ID'),'torch':torch.__version__,'numpy':np.__version__,'python':sys.version,'device':'CPU','status':'new executions, not historical recovery'}
    dump(out/'configuration.json',params)
    original=C.build_matched
    init=defaultdict(dict)
    active=None
    builds={}
    def instrumented(seed,variants,**kw):
        requested=kw.copy()
        if a.dataset=='sst2':
            meta=json.loads((data/'sst2_ind.meta.json').read_text())
            kw['vocab']=max(kw['vocab'],meta['realized_vocab'])
        models=original(seed,variants,**kw)
        group=str((active[0],active[3],active[4],active[5] if active[0]!='bridge' else 'qk'))
        for v,m in models.items():
            h=hashlib.sha256()
            for k,t in m.state_dict().items():h.update(k.encode());h.update(t.detach().numpy().tobytes())
            init[group][v]=h.hexdigest()
            controls=model_controls(m)
            assert controls['qk_norm']==bool(kw.get('qk_norm',False))
            assert controls['softcap']==float(kw.get('softcap',0.0))
            builds[str(active)]={'requested':requested,'actual':kw,'initial_sha256':h.hexdigest(),**controls}
            if active[0]=='bridge':assert controls['qk_norm']
        dump(out/'initialization.json',builds)
        return models
    C.build_matched=instrumented
    epochs=8 if a.dataset=='regime' else (3 if a.dataset=='lm' else 2)
    n={'regime':6000,'gain':2000,'sst2':2000,'lm':96000//128}[a.dataset]
    dump(out/'epoch_order_sha256.json',{str(ep):hashlib.sha256(C.epoch_order(n,a.seed,ep).tobytes()).hexdigest() for ep in range(epochs)})
    for j in plan:
        active=j; r=R.run_one(j)
        metric=r.get('test_acc',r.get('ppl'));assert np.isfinite(metric)
        if a.dataset=='sst2':assert 0<=r['test_acc']<=1 and 0<=r['testB_acc']<=1
        if a.dataset=='regime':
            assert len(r['curve'])==8 and all('sigma_within_row' in row['probe'] for row in r['curve'])
        print(j,metric,flush=True)
    assert set(C.load_results())==set(plan)
    rows=[json.loads(l) for l in (out/'results.jsonl').read_text().splitlines()]
    assert len(rows)==len(plan)
    assert all(len(v)==3 and len(set(v.values()))==1 for v in init.values()),init
    dump(out/'complete.json',{'records':len(rows),'results_sha256':sha(out/'results.jsonl'),'initialization_sha256':sha(out/'initialization.json'),'config_sha256':sha(out/'configuration.json'),'epoch_order_sha256':sha(out/'epoch_order_sha256.json')})
if __name__=='__main__':main()
