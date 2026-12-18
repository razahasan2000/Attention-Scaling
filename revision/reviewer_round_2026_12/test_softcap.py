"""Actual PyTorch softcap propagation and matched initialisation validation."""
import hashlib,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'scripts/experiments'))
import common as C
torch.set_num_threads(1)
kw=dict(vocab=12000,d_model=128,n_heads=4,n_layers=2,d_ff=256,dropout=.1,max_len=64,task='classification',n_classes=4,logit_gain=32)
def h(m):
    digest=hashlib.sha256()
    for name,t in m.state_dict().items():digest.update(name.encode());digest.update(t.detach().numpy().tobytes())
    return digest.hexdigest()
rows=[]
for seed in range(1001,1009):
    u=C.build_matched(seed,C.VARIANTS,softcap=0,**kw)
    c=C.build_matched(seed,C.VARIANTS,softcap=3,**kw)
    vals={h(x) for x in list(u.values())+list(c.values())}
    assert len(vals)==1
    assert all(b.attn.softcap==3 for m in c.values() for b in m.layers)
    assert all(b.attn.softcap==0 for m in u.values() for b in m.layers)
    rows.append({'seed':seed,'initial_state_sha256':next(iter(vals))})
# Test attention output for deliberately nonuniform logits, independent of training.
q=torch.tensor([[[[1.,0.]]]])
k=torch.tensor([[[[-8.,0.],[1.,0.],[13.,0.]]]])
v=torch.tensor([[[[1.,0.],[0.,1.],[1.,1.]]]])
a=C.Attention('standard',2,softcap=0)(q,k,v)
b=C.Attention('standard',2,softcap=3)(q,k,v)
diff=float((a-b).abs().max());assert diff>1e-3
out={'matched_seed_state_hashes':rows,'softcap_forward_max_absolute_difference':diff,'torch':torch.__version__}
p=Path(__file__).resolve().parent/'executed'/'softcap_unit_test.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
