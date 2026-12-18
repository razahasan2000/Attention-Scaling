"""Construct new immutable processed data and split-index manifests."""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
BASE=Path(__file__).resolve().parent
SOURCES={
'agnews_train.csv':('https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/train.csv','76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e'),
'agnews_test.csv':('https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv','521465c2428ed7f02f8d6db6ffdd4b5447c1c701962353eb2c40d548c3c85699'),
'sst2_train.parquet':('https://huggingface.co/datasets/stanfordnlp/sst2/resolve/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/data/train-00000-of-00001.parquet','c7921283b75a42e685f50edecb96798607ea0fcbfd0739ee8975f22c12d55f09'),
'sst2_val.parquet':('https://huggingface.co/datasets/stanfordnlp/sst2/resolve/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/data/validation-00000-of-00001.parquet','fb00fe008f6828f86ba2beda8415a4cf5da0c884f21c5f238c87131b5aa19529'),
'wt2_train.parquet':('https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet','e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'),
'wt2_valid.parquet':('https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet','204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c')}
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('agnews','sst2','lm'),required=True);a=p.parse_args()
    out=BASE/'prepared'/a.dataset; out.mkdir(parents=True,exist_ok=False)
    raw=BASE/'source_cache'/a.dataset;raw.mkdir(parents=True,exist_ok=True)
    os.environ.update(AS_LIVE_ROOT=str(ROOT),AS_RAW=str(raw),AS_PROC=str(out),AS_RESULTS=str(BASE/'forbidden_training_in_prep'))
    sys.path[:0]=[str(ROOT/'revision/code'),str(ROOT/'scripts/experiments')]
    import common as C
    from prepare_data import prep_classification, load_agnews, prep_lm
    from prepare_revision_data import load_agnews_raw
    names={'agnews':('agnews_train.csv','agnews_test.csv'),'sst2':('sst2_train.parquet','sst2_val.parquet'),'lm':('wt2_train.parquet','wt2_valid.parquet')}[a.dataset]
    for name in names:
        url,h=SOURCES[name];path=raw/name
        if not path.exists(): subprocess.run(['curl','--fail','--location','--retry','3','--max-time','180',url,'-o',str(path)],check=True)
        assert sha(path)==h, f'Unexpected dataset bytes: {name}: {sha(path)}'
    def save_cls(name, pools, seq, vocab):
        d={}
        for suffix,rows in pools.items():
            d['X'+suffix]=np.array([C.encode(C.tokenize_words(t),vocab,seq) for _,t in rows],dtype=np.int32)
            d['y'+suffix]=np.array([y for y,_ in rows],dtype=np.int64)
        np.savez_compressed(out/(name+'.npz'),**d)
        (out/(name+'.meta.json')).write_text(json.dumps({'realized_vocab':len(vocab),'seq':seq,'rows':{k:len(v) for k,v in pools.items()}},indent=2))
        (out/(name+'.vocab.json')).write_text(json.dumps(vocab,sort_keys=True))
    if a.dataset=='agnews':
        prep_classification('agnews',load_agnews)
        tr,te=load_agnews_raw();assert len(tr)==120000 and len(te)==7600
        rng=np.random.RandomState(42);tperm=rng.permutation(len(tr));vperm=rng.permutation(len(te))
        np.savez_compressed(out/'agnews.indices.npz',train=tperm[:2000],validation=tperm[2000:2500],test=vperm[:4000])
        # The historical 6000-example split is absent. Freeze this new disjoint
        # training/validation split before observing any outcome.
        tri,vi,ti=tperm[:6000],tperm[6000:6500],vperm[:4000]
        trows=[tr[i] for i in tri];vrows=[tr[i] for i in vi];test=[te[i] for i in ti]
        vocab=C.build_vocab([C.tokenize_words(t) for _,t in trows],12000,2)
        save_cls('agnews_big',{'tr':trows,'va':vrows,'t':test},64,vocab)
        np.savez_compressed(out/'agnews_big.indices.npz',train=tri,validation=vi,test=ti)
    elif a.dataset=='sst2':
        tr,dev=(pd.read_parquet(raw/n) for n in names)
        assert len(tr)==67349 and len(dev)==872
        for frame in (tr,dev):
            assert frame['idx'].tolist()==list(range(len(frame)))
            assert set(frame.label)=={0,1}
        trrows=list(zip(tr.label.tolist(),tr.sentence.tolist()));devrows=list(zip(dev.label.tolist(),dev.sentence.tolist()))
        perm=np.random.RandomState(42).permutation(len(tr));dperm=np.random.RandomState(42).permutation(len(dev))
        tri,vi,ai,bi=perm[:2000],perm[2000:2500],dperm[:436],dperm[436:]
        trows=[trrows[i] for i in tri]
        vocab=C.build_vocab([C.tokenize_words(t) for _,t in trows],8000,2)
        save_cls('sst2_ind',{'tr':trows,'va':[trrows[i] for i in vi],'a':[devrows[i] for i in ai],'b':[devrows[i] for i in bi]},64,vocab)
        np.savez_compressed(out/'sst2_ind.indices.npz',train=tri,validation=vi,evalA=ai,evalB=bi)
    else:
        prep_lm()
        assert len(np.load(out/'wikitext2_train.npy'))==96000
        assert len(np.load(out/'wikitext2_valid.npy'))==40000
    manifest={'dataset':a.dataset,'sources':{n:{'url':SOURCES[n][0],'sha256':sha(raw/n)} for n in names},'prepared':{f.name:sha(f) for f in sorted(out.iterdir())},'numpy':np.__version__,'protocol':'fresh reconstruction; original historical split and checkpoints unavailable'}
    (out/'data_manifest.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__': main()
