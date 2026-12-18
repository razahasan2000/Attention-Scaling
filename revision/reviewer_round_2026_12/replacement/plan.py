"""Frozen fresh follow-up schedule, independent of training dependencies."""
from collections import Counter
VARIANTS=('standard','dk','temp')

def jobs(dataset,seed):
    if dataset=='sst2' and 1001<=seed<=1025:
        return [('sst2ind','sst2_ind',v,32,seed,'') for v in VARIANTS]
    if dataset=='regime' and 1001<=seed<=1007:
        return [(p,'agnews_big',v,dk,seed,spec) for p,dk,spec in [('regime',32,'big'),('regime128',128,'big_dk128')] for v in VARIANTS]
    if dataset=='gain' and 1001<=seed<=1004:
        return [('gain','agnews',v,32,seed,f'g{g}') for g in (1,2,4,8,16) for v in VARIANTS]+[('bridge','agnews',v,32,seed,'qk_'+s) for v,s in zip(VARIANTS,('std','dk','temp'))]
    if dataset=='lm' and 1001<=seed<=1003:
        return [('lmgain','wikitext2',v,32,seed,f's128_g{g}') for g in (1,4) for v in VARIANTS]
    raise ValueError((dataset,seed))

SCHEDULE={'sst2':range(1001,1026),'regime':range(1001,1008),'gain':range(1001,1005),'lm':range(1001,1004)}
if __name__=='__main__':
    alljobs=[j for ds,seeds in SCHEDULE.items() for seed in seeds for j in jobs(ds,seed)]
    assert len(alljobs)==len(set(alljobs))==207
    print(Counter(j[0] for j in alljobs))
