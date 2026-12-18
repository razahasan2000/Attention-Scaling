"""Fresh AG News runs; separate raw directory, explicit gate on softcap."""
import os, sys, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.environ['AS_LIVE_ROOT']=str(ROOT)
os.environ['AS_RAW']=str(ROOT/'data/raw')
os.environ['AS_PROC']=str(ROOT/'data/proc')
os.environ['AS_RESULTS']=str(Path(__file__).resolve().parent/'fresh_runs')
sys.path[:0]=[str(ROOT/'revision/code'),str(ROOT/'scripts/experiments')]
from multiprocessing import Pool
import common as C
from prepare_revision_data import prep_agnews_stage1
from prepare_data import prep_classification, load_agnews
import runner_v2 as R
import torch
from pathlib import Path
out=Path(os.environ['AS_RESULTS']);out.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def job(j):
    r=R.run_one(j)
    if j[0]=='bridge' and j[5].startswith('cap3'):
        assert r['probe']['softcap']==3.,r
    print(j,'=>',r['test_acc'],flush=True)
    return r
if __name__=='__main__':
    os.makedirs(os.environ['AS_PROC'],exist_ok=True)
    prep_classification('agnews',load_agnews)
    prep_agnews_stage1()
    config={'torch':torch.__version__,'device':'CPU','dataset_source':'https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/','hashes':{str(p.relative_to(ROOT)):sha(p) for p in [*Path(os.environ['AS_RAW']).glob('agnews*.csv'),*Path(os.environ['AS_PROC']).glob('agnews*.npz'),ROOT/'scripts/experiments/common.py',ROOT/'revision/code/runner_v2.py']},'stage1_status':'fresh 25-seed reconstruction protocol; not exact original reproduction; original split/checkpoints absent','seeds':list(range(1001,1026))}
    (out/'configuration.json').write_text(json.dumps(config,indent=2))
    # cap + freshly executed uncapped controls, plus 4 new gain32 seeds.
    cap=[j for j in R.jobs_for('bridge') if j[5].startswith('cap3')]
    controls=[j for j in R.jobs_for('gain') if j[5]=='g32']
    jobs=cap+controls+R.jobs_for('gain32x')+R.jobs_for('stage1recon')
    done=C.load_results();jobs=[j for j in jobs if j not in done]
    with Pool(6) as pool:
        for _ in pool.imap_unordered(job,jobs):pass
