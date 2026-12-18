"""Compatibility entry point for the validated December 2026 GPT-2 probe.

The previous implementation treated attention block output as q,k,v and set
an attribute not guaranteed to control attention. It must not be used for
new measurements. Historical source is retained in Git history.
This entry point uses verified Q-projection intervention and mask-valid
query-weighted within-row variance. It writes separate raw JSONL records.
"""
import argparse
from pathlib import Path
import subprocess
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',default='gpt2,gpt2-medium')
    p.add_argument('--nseq',type=int,default=160)
    p.add_argument('--seqlen',type=int,default=128)
    p.add_argument('--batch',type=int,default=2)
    args=p.parse_args()
    if args.seqlen!=128:p.error('Validated reviewer probe uses fixed 128-token windows.')
    probe=Path(__file__).resolve().parents[1]/'reviewer_round_2026_12'/'probe_gpt2.py'
    for name in args.models.split(','):
        if name not in ('gpt2','gpt2-medium'):p.error('Use gpt2 and/or gpt2-medium.')
        subprocess.run([sys.executable,str(probe),'--model',name,'--nseq',str(args.nseq),'--batch',str(args.batch)],check=True)
if __name__=='__main__':main()
