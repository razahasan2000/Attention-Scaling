"""Frontier re-probe v2: GPT-2 divisor swap with the CORRECTED diagnostic.

Adds per-layer within-row centred sigma (sigma_wr) alongside the legacy pooled
sigma over causally valid entries, so Table 12 / S18.4 can be re-reported
under both definitions. All other protocol choices are identical to the
committed frontier_gpt2.py (WikiText-2 validation, 160 non-overlapping
128-token windows, inference-time divisor swap only).

Output: revision/experiments/raw_results/frontier_gpt2_v2.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS = os.path.join(REPO, "revision", "experiments", "raw_results")
TAU = 2.0


def scalings(d_head):
    return {"standard": d_head ** -0.5,
            "dk": float(d_head) ** -1.0,
            "temp": (TAU * math.sqrt(d_head)) ** -1.0}


def build_tokens(nseq, seqlen):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    df = pd.read_parquet(os.path.join(
    os.environ.get("AS_RAW", os.path.join(os.path.dirname(REPO), "data", "raw")),
    "wt2_valid.parquet"))
    stream = tok("\n\n".join(df["text"].tolist()), return_tensors="np")["input_ids"][0]
    n = min(nseq, len(stream) // seqlen - 1)
    seqs = np.array([stream[i * seqlen:(i + 1) * seqlen] for i in range(n)])
    return torch.from_numpy(seqs).long(), tok


@torch.no_grad()
def ppl_pass(model, seqs, bs=8):
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    for i in range(0, len(seqs), bs):
        ids = seqs[i:i + bs]
        logits = model(ids).logits[:, :-1, :]
        tgt = ids[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                              tgt.reshape(-1), reduction="sum")
        tot_nll += float(nll)
        tot_tok += tgt.numel()
    return math.exp(tot_nll / tot_tok), tot_nll / tot_tok


@torch.no_grad()
def stats_pass_v2(model, seqs, d_head, bs=2, max_batches=3):
    """Per-layer operating point: legacy pooled sigma (valid entries) + within-row sigma."""
    sc = scalings(d_head)
    n_layers = model.config.n_layer
    acc = [{"raw_sq": 0.0, "raw_n": 0, "wr_sq": 0.0, "wr_rows": 0,
            "kl_sd_dk": 0.0, "kl_sd_tp": 0.0,
            "H": {k: 0.0 for k in sc}, "nb": 0} for _ in range(n_layers)]

    def make_hook(li):
        def hook(module, inp, out):
            q, k, v = out
            L = q.size(-2)
            keep = torch.tril(torch.ones(L, L, dtype=torch.bool, device=q.device))
            raw = torch.matmul(q, k.transpose(-2, -1))           # (B,H,L,L)
            rv = raw.masked_select(keep)                         # valid entries
            a = acc[li]
            a["raw_sq"] += float(rv.pow(2).sum())
            a["raw_n"] += rv.numel()
            # within-row: centre each row's valid entries by the row mean
            zc = raw - raw.masked_fill(~keep, 0).sum(-1, keepdim=True) / keep.sum(-1, keepdim=True)
            zc = zc.masked_fill(~keep, 0.0)
            a["wr_sq"] += float(zc.pow(2).sum())
            a["wr_rows"] += int(keep.sum()) * q.size(0) * q.size(1)
            for name, b in sc.items():
                z = raw * b
                z = z.masked_fill(~keep, float("-inf"))
                w = F.softmax(z, -1)
                ent = -(w.clamp(min=1e-12).log() * w).sum(-1)
                a["H"][name] += float(ent.sum())
            b_std, b_dk, b_tp = sc["standard"], sc["dk"], sc["temp"]
            z_std = raw * b_std
            z_std = z_std.masked_fill(~keep, float("-inf"))
            lq = z_std - torch.logsumexp(z_std, -1, keepdim=True)
            for b, key in ((b_dk, "kl_sd_dk"), (b_tp, "kl_sd_tp")):
                z2 = raw * b
                z2 = z2.masked_fill(~keep, float("-inf"))
                lq2 = z2 - torch.logsumexp(z2, -1, keepdim=True)
                kl = (lq.exp() * (lq - lq2)).sum(-1)
                a[key] += float(kl.sum())
            a["nb"] += raw.size(0) * raw.size(1) * L
        return hook

    hooks = []
    handles = []
    for li, block in enumerate(model.transformer.h):
        hooks.append(make_hook(li))
        handles.append(block.attn.register_forward_hook(hooks[li]))
    for i in range(0, min(len(seqs), bs * max_batches), bs):
        model(seqs[i:i + bs])
    for h in handles:
        h.remove()

    rows = []
    for li, a in enumerate(acc):
        sigma_valid = math.sqrt(a["raw_sq"] / a["raw_n"])
        sigma_wr = math.sqrt(a["wr_sq"] / a["wr_rows"])
        row = {"layer": li + 1, "sigma_raw": round(sigma_valid, 4),
               "sigma_within_row": round(sigma_wr, 4)}
        for name, b in sc.items():
            row[f"sigma_post_{name}"] = round(sigma_valid * b, 4)
            row[f"H_{name}"] = round(a["H"][name] / a["nb"], 4)
        row["kl_std_dk"] = round(a["kl_sd_dk"] / a["nb"], 5)
        row["kl_std_temp"] = round(a["kl_sd_tp"] / a["nb"], 5)
        nbar = (L + 1) / 2
        row["law_kl_std_dk_raw"] = round(0.5 * (sc["standard"] - sc["dk"]) ** 2
                                         * sigma_valid ** 2 * (1 - 1 / nbar), 5)
        row["law_kl_std_dk_wr"] = round(0.5 * (sc["standard"] - sc["dk"]) ** 2
                                        * sigma_wr ** 2 * (1 - 1 / nbar), 5)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt2,gpt2-medium")
    ap.add_argument("--nseq", type=int, default=160)
    ap.add_argument("--seqlen", type=int, default=128)
    a = ap.parse_args()
    seqs, tok = build_tokens(a.nseq, a.seqlen)
    out = {"protocol": {"nseq": len(seqs), "seqlen": a.seqlen,
                        "note": "inference-time divisor swap; no fine-tuning"},
           "models": {}}
    from transformers import AutoModelForCausalLM
    for name in a.models.split(","):
        print("loading", name, flush=True)
        model = AutoModelForCausalLM.from_pretrained(f"openai-community/{name}")
        model.eval()
        ppl_std, nll_std = ppl_pass(model, seqs)
        # swap divisors in attention
        d_head = model.config.n_embd // model.config.n_head
        sc = scalings(d_head)
        orig = []
        for block in model.transformer.h:
            orig.append(block.attn.scale if hasattr(block.attn, "scale") else None)
        ppl = {"standard": ppl_std}
        for variant in ("dk", "temp"):
            b = sc[variant]
            for block in model.transformer.h:
                block.attn.scale = b
            ppl[variant], _ = ppl_pass(model, seqs)
        for block, o in zip(model.transformer.h, orig):
            if o is not None:
                block.attn.scale = o
        print(name, "ppl:", ppl, flush=True)
        stats = stats_pass_v2(model, seqs, d_head)
        entry = {"n_params": sum(p.numel() for p in model.parameters()),
                 "n_layer": model.config.n_layer, "d_head": d_head,
                 "ppl": ppl,
                 "ppl_delta_pct": {k: round(100 * (ppl[k] / ppl["standard"] - 1), 2)
                                   for k in ("dk", "temp")},
                 "layers": stats,
                 "sigma_raw_mean": round(float(np.mean([r["sigma_raw"] for r in stats])), 3),
                 "sigma_within_row_mean": round(float(np.mean([r["sigma_within_row"] for r in stats])), 3),
                 "kl_std_dk_mean": round(float(np.mean([r["kl_std_dk"] for r in stats])), 4),
                 "H_std_mean": round(float(np.mean([r["H_standard"] for r in stats])), 3),
                 "H_dk_mean": round(float(np.mean([r["H_dk"] for r in stats])), 3)}
        out["models"][name] = entry
        del model
        import gc
        gc.collect()
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "frontier_gpt2_v2.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "layers"}
                      for k, v in out["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
