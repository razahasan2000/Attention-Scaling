"""Smoke test real models and diagnostics before launching the full matrix.

Synthetic inputs are only smoke-test tensors, never research records.
"""
import hashlib, sys
from pathlib import Path
import torch
from run_shard import ROOT, model_controls

sys.path[:0]=[str(ROOT/'revision/code'),str(ROOT/'scripts/experiments')]
import common as C
import runner_v2 as R

C.set_threads()
def state_hash(m):
    h=hashlib.sha256()
    for k,t in m.state_dict().items():h.update(k.encode());h.update(t.detach().numpy().tobytes())
    return h.hexdigest()

protocols=[
    ('sst2',dict(vocab=1870,d_model=128,n_heads=4,n_layers=2,d_ff=256,dropout=.1,max_len=64,task='classification',n_classes=2)),
    ('regime32',dict(vocab=12000,d_model=128,n_heads=4,n_layers=2,d_ff=256,dropout=.1,max_len=64,task='classification',n_classes=4)),
    ('regime128',dict(vocab=12000,d_model=128,n_heads=1,n_layers=2,d_ff=256,dropout=.1,max_len=64,task='classification',n_classes=4)),
    ('gain',dict(vocab=12000,d_model=128,n_heads=4,n_layers=2,d_ff=256,dropout=.1,max_len=64,task='classification',n_classes=4,logit_gain=16)),
    ('qk',dict(vocab=12000,d_model=128,n_heads=4,n_layers=2,d_ff=256,dropout=.1,max_len=64,task='classification',n_classes=4,qk_norm=True)),
    ('lm',dict(vocab=8000,d_model=96,n_heads=3,n_layers=2,d_ff=192,dropout=.1,max_len=128,task='lm',logit_gain=4)),
]
for name,kw in protocols:
    hashes=[]
    for variant in C.VARIANTS:
        m=C.build_matched(1001,[variant],**kw)[variant]
        controls=model_controls(m);assert controls['qk_norm']==bool(kw.get('qk_norm',False)); assert controls['softcap']==0
        hashes.append(state_hash(m))
        ids=torch.tensor([[2,3,4,5,6,0,0,0],[6,5,4,3,2,1,2,3]],dtype=torch.long)
        with torch.no_grad():
            m.eval(); y=m(ids)
            assert torch.isfinite(y).all()
            probe=R.probe_summary_v2(R.probe_v2(m,ids))
            assert probe['sigma_within_row']>=0
    assert len(set(hashes))==1,(name,hashes)
    print(name,'passed matched initialization, controls, forward and diagnostic checks')
