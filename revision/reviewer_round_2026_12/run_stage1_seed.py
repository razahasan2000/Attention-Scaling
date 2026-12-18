"""Run one complete three-variant Stage-1 reconstruction seed on a CPU worker."""
import argparse, hashlib, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);a=ap.parse_args()
assert 1001<=a.seed<=1025
out=Path(__file__).resolve().parent/'stage1_shards'/str(a.seed)
out.mkdir(parents=True,exist_ok=True)
os.environ.update(AS_LIVE_ROOT=str(ROOT),AS_RAW=str(ROOT/'data/raw'),AS_PROC=str(ROOT/'data/proc'),AS_RESULTS=str(out))
sys.path[:0]=[str(ROOT/'revision/code'),str(ROOT/'scripts/experiments')]
from prepare_revision_data import prep_agnews_stage1
import common as C
import runner_v2 as R
import torch
hashes={}
for name,expected in [('agnews_train.csv','76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e'),('agnews_test.csv','521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699')]:
    p=ROOT/'data/raw'/name; got=hashlib.sha256(p.read_bytes()).hexdigest()
    assert got==expected,(name,got,expected)
    hashes[name]=got
Path(os.environ['AS_PROC']).mkdir(exist_ok=True)
prep_agnews_stage1()
processed=ROOT/'data/proc/agnews_stage1.npz'
meta=json.loads((ROOT/'data/proc/agnews_stage1.meta.json').read_text())
assert meta['vocab']==15471
# Archive exact initial state hash, split indices and deterministic epoch order hashes.
import numpy as np
rng=np.random.RandomState(42);train_perm=rng.permutation(120000);test_perm=rng.permutation(7600)
np.savez_compressed(out/'indices.npz',train=train_perm[:10000],validation=train_perm[10000:12000],test=test_perm)
models=C.build_matched(a.seed,C.VARIANTS,vocab=15471,d_model=128,n_heads=4,n_layers=2,d_ff=256,dropout=.1,max_len=128,task='classification',n_classes=4)
def statehash(m):
    h=hashlib.sha256()
    for k,t in m.state_dict().items():h.update(k.encode());h.update(t.detach().numpy().tobytes())
    return h.hexdigest()
state={v:statehash(m) for v,m in models.items()};assert len(set(state.values()))==1
del models
config={'seed':a.seed,'raw_sha256':hashes,'processed_sha256':hashlib.sha256(processed.read_bytes()).hexdigest(),'initial_state_sha256':state,'epoch_orders_sha256':{str(ep):hashlib.sha256(C.epoch_order(10000,a.seed,ep).tobytes()).hexdigest() for ep in range(2)},'torch':torch.__version__,'protocol':'Stage-1-scale fresh reconstruction; historical exact code/checkpoints unavailable'}
(out/'configuration.json').write_text(json.dumps(config,indent=2))
done=C.load_results()
for v in C.VARIANTS:
    j=('stage1recon','agnews_stage1',v,32,a.seed,'')
    if j not in done:
        r=R.run_one(j);print(j,r['test_acc'],flush=True)
assert len(C.load_results())==3
