"""GPT-2 inference perturbation; capture unscaled QK via c_attn hooks.
Default 160 contiguous 128-token validation blocks. Append raw batch metrics.
Local model directories are required; no weights are modified.
"""
import argparse, json, math, hashlib
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'fresh_runs'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['gpt2','gpt2-medium'],required=True);ap.add_argument('--nseq',type=int,default=160);ap.add_argument('--batch',type=int,default=2);a=ap.parse_args()
    torch.set_num_threads(2)
    path=ROOT/'data/models'/a.model
    tok=AutoTokenizer.from_pretrained(ROOT/'data/models/gpt2',local_files_only=True)
    df=pd.read_parquet(ROOT/'data/raw/wt2_valid.parquet')
    ids=tok('\n\n'.join(df['text'].tolist()),return_tensors='pt',verbose=False)['input_ids'][0]
    n=min(a.nseq,len(ids)//128-1);seqs=ids[:n*128].reshape(n,128)
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,attn_implementation='eager').eval()
    assert model.config.scale_attn_weights and not model.config.scale_attn_by_inverse_layer_idx
    E=model.config.n_embd; H=model.config.n_head; d=E//H
    factors={'standard':1.,'dk':1/math.sqrt(d),'temp':.5}
    hooks=[]; acc=[]; ratio=1.
    keep=torch.ones(128,128,dtype=torch.bool).tril()
    count=keep.sum(-1)
    def hook(li):
        def f(module,arg,out):
            q,k,v=out.split(E,dim=-1)
            if ratio==1 and batch_start<8:
                Q=q.reshape(q.shape[0],128,H,d).transpose(1,2)
                K=k.reshape(k.shape[0],128,H,d).transpose(1,2)
                raw=(Q@K.transpose(-1,-2)).double()
                valid=raw.masked_fill(~keep,0.)
                mu=valid.sum(-1)/count
                var=((raw-mu.unsqueeze(-1)).masked_fill(~keep,0.)**2).sum(-1)/count
                logp={}
                for name,r in factors.items():
                    l=(raw*(r/math.sqrt(d))).masked_fill(~keep,-torch.inf)
                    logp[name]=l-torch.logsumexp(l,-1,keepdim=True)
                p=logp['standard'].exp()
                Hs={key:float(-(lp.exp()*lp.masked_fill(~keep,0)).sum()) for key,lp in logp.items()}
                KLs={key:float((p*(logp['standard'].masked_fill(~keep,0)-lp.masked_fill(~keep,0))).sum()) for key,lp in logp.items() if key!='standard'}
                acc.append({'layer':li+1,'query_rows':var.numel(),'sum_row_variance':float(var.sum()),'raw_sum':float(valid.sum()),'raw_square_sum':float((valid**2).sum()),'valid_entries':int(count.sum()*q.shape[0]*H),'entropy_sum':Hs,'kl_sum':KLs})
            return torch.cat((q*ratio,k,v),dim=-1) if ratio!=1 else out
        return f
    for li,b in enumerate(model.transformer.h):hooks.append(b.attn.c_attn.register_forward_hook(hook(li)))
    OUT.mkdir(exist_ok=True)
    p=OUT/f'{a.model}_batches.jsonl'
    if p.exists():raise FileExistsError(p)
    # Same input, compare full output logits under intervention; baseline/alternative must differ.
    batch_start=0
    with torch.inference_mode():
        ratio=1.;base=model(seqs[:1],use_cache=False).logits
        ratio=factors['dk'];alt=model(seqs[:1],use_cache=False).logits
        delta=float((base-alt).abs().max());assert delta>1e-4
        with p.open('x') as f:
            f.write(json.dumps({'type':'setup','model':a.model,'nseq':n,'seqlen':128,'token_sha256':hashlib.sha256(seqs.numpy().tobytes()).hexdigest(),'intervention_max_logit_difference':delta,'torch':torch.__version__})+'\n')
            for variant,ratio in factors.items():
                for batch_start in range(0,n,a.batch):
                    acc.clear();x=seqs[batch_start:batch_start+a.batch]
                    logits=model(x,use_cache=False).logits[:,:-1]
                    target=x[:,1:]
                    nll=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),target.reshape(-1),reduction='sum')
                    row={'variant':variant,'batch_start':batch_start,'tokens':target.numel(),'nll_sum':float(nll),'layers':acc}
                    f.write(json.dumps(row)+'\n');f.flush()
                    print(a.model,variant,batch_start,flush=True)
    for h in hooks:h.remove()
if __name__=='__main__':main()
