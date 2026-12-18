"""Revision runner (WP2 recomputation + WP7/WP8/WP9 new experiments).

Writes to a SEPARATE append-only record file (revision/experiments/raw_results/
results_v2.jsonl) via AS_RESULTS; the original results.jsonl is never touched.
Resume-safe on the same (phase, dataset, variant, dk, seed, spec) keys.

New probe (probe_v2) records per layer:
  sigma_raw_pooled_all  - legacy pooled std over ALL entries (committed definition)
  sigma_pooled_valid    - pooled std over mask-valid entries only
  sigma_within_row      - corrected: sqrt mean within-row centred variance,
                          real-query weighted
  entropy_own / maxw_own / kl_* - unchanged per-row quantities (invariant)
"""
import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# route all new records to the revision results file - MUST precede the
# common import because common.RESULTS_DIR is fixed at import time
os.environ.setdefault("AS_RESULTS", os.path.join(REPO, "revision", "reviewer_round_2026_12", "fresh_runs"))
LIVE_ROOT = os.environ.get("AS_LIVE_ROOT",
            REPO)  # dir holding data/ and scripts/
sys.path.insert(0, os.path.join(LIVE_ROOT, "scripts", "experiments"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag_v2 as D
import common as C

PROC = os.environ.get("AS_PROC", os.path.join(LIVE_ROOT, "data", "proc"))


def probe_v2(model, ids):
    """Probe with both legacy and corrected sigma diagnostics."""
    was_training = model.training
    model.eval()
    L = ids.size(1)
    causal = (model.task == "lm") if model.causal_override is None \
        else bool(model.causal_override)
    mask = model.build_mask(ids, causal)
    d_k = model.layers[0].attn.d_k
    div = {"standard": math.sqrt(d_k), "dk": float(d_k),
           "temp": C.TAU * math.sqrt(d_k)}
    g = model.layers[0].logit_gain
    cap = model.layers[0].attn.softcap
    own = model.variant if model.variant in div else None
    out = {"gain": g, "softcap": cap, "divisor": own, "d_k": d_k, "layers": []}
    key_q = (ids != 0)
    x = model.drop(model.tok(ids) + model.pos[:, :L, :])

    def row_stats(w):
        ent = -(w.clamp(min=1e-12).log() * w).sum(-1)
        return ent, w.max(-1).values

    def agg(per_row):
        v = per_row.mean(1)
        if mask.size(2) == 1:
            roww = key_q.float()
        else:
            roww = torch.ones_like(v)
        return float((v * roww).sum() / roww.sum().clamp(min=1.0))

    def sm(c):
        z = raw * (1.0 / c)
        z = z.masked_fill(mask == 0, float("-inf"))
        return torch.nan_to_num(F.softmax(z, -1))

    with torch.no_grad():
        for li, blk in enumerate(model.layers):
            q, k = blk.qk(x)
            raw = torch.matmul(q, k.transpose(-2, -1))
            if mask.size(2) == 1:
                valid = mask.expand(raw.shape)
                roww = key_q[:, None, :].expand(raw.shape[0], raw.shape[1], L)
            else:
                valid = mask.expand(raw.shape)
                roww = key_q[:, None, :].expand(raw.shape[0], raw.shape[1], L)
            s_wr, _ = D.within_row_sigma(raw, valid, row_weights=roww)
            entry = {"layer": li + 1,
                     "sigma_raw": round(D.pooled_sigma(raw), 4),          # legacy
                     "sigma_pooled_valid": round(D.pooled_sigma(raw, valid), 4),
                     "sigma_within_row": round(s_wr, 4)}
            if own is not None:
                z = raw * (1.0 / div[own])
                if cap > 0.0:
                    z = cap * torch.tanh(z / cap)
                z = torch.clamp(z, -50.0, 50.0).masked_fill(mask == 0, float("-inf"))
                w_own = torch.nan_to_num(F.softmax(z, -1))
                ent, mx = row_stats(w_own)
                entry["entropy_own"] = round(agg(ent), 4)
                entry["maxw_own"] = round(agg(mx), 4)
                w_sd, w_dk, w_tp = sm(div["standard"]), sm(div["dk"]), sm(div["temp"])
                eps = 1e-12
                kl_sd_dk = (w_sd * ((w_sd + eps).log() - (w_dk + eps).log())).sum(-1)
                kl_sd_tp = (w_sd * ((w_sd + eps).log() - (w_tp + eps).log())).sum(-1)
                entry["kl_std_dk"] = round(agg(kl_sd_dk), 5)
                entry["kl_std_temp"] = round(agg(kl_sd_tp), 5)
            out["layers"].append(entry)
            x = blk(x, mask)
    if was_training:
        model.train()
    return out


def probe_summary_v2(pd_):
    lay = pd_["layers"]
    n = len(lay)
    s = {"gain": pd_["gain"], "softcap": pd_["softcap"], "divisor": pd_["divisor"],
         "sigma_raw": round(sum(l["sigma_raw"] for l in lay) / n, 4),
         "sigma_pooled_valid": round(sum(l["sigma_pooled_valid"] for l in lay) / n, 4),
         "sigma_within_row": round(sum(l["sigma_within_row"] for l in lay) / n, 4)}
    for k in ("entropy_own", "maxw_own", "kl_std_dk", "kl_std_temp"):
        if k in lay[0]:
            s[k] = round(sum(l[k] for l in lay) / n, 5)
    if pd_["divisor"]:
        divmap = {"standard": math.sqrt(pd_["d_k"]), "dk": float(pd_["d_k"]),
                  "temp": C.TAU * math.sqrt(pd_["d_k"])}
        s["sigma_post_own"] = round(s["sigma_raw"] / divmap[pd_["divisor"]], 4)
        s["sigma_post_own_wr"] = round(s["sigma_within_row"] / divmap[pd_["divisor"]], 4)
    return s


def load_cls(name):
    d = np.load(f"{PROC}/{name}.npz")
    keys = d.files
    return d


def run_one(job):
    phase, ds, variant, dk, seed, spec = job
    C.set_threads()
    t0 = time.time()
    rec = {"phase": phase, "dataset": ds, "variant": variant, "dk": dk,
           "seed": seed, "arm": "", "spec": spec}

    if phase == "gain":
        g = int(spec[1:])
        d = load_cls("agnews")
        models = C.build_matched(seed, [variant], vocab=12000, d_model=128,
                                 n_heads=4, n_layers=2, d_ff=256, dropout=0.1,
                                 max_len=64, task="classification", n_classes=4,
                                 logit_gain=g)
        res = C.train_cls(models[variant], d["Xtr"], d["ytr"], d["Xva"], d["yva"],
                          seed, epochs=2, bs=32, lr=3e-4, Xte=d["Xt"], yte=d["yt"])
        res["probe"] = probe_summary_v2(
            probe_v2(models[variant], torch.from_numpy(d["Xva"][:256]).long()))
        rec["gain"] = g
        rec.update(res)

    elif phase == "gain32x":
        # extra matched seeds for the g=32 reversal arm (WP9)
        g = 32
        d = load_cls("agnews")
        models = C.build_matched(seed, [variant], vocab=12000, d_model=128,
                                 n_heads=4, n_layers=2, d_ff=256, dropout=0.1,
                                 max_len=64, task="classification", n_classes=4,
                                 logit_gain=g)
        res = C.train_cls(models[variant], d["Xtr"], d["ytr"], d["Xva"], d["yva"],
                          seed, epochs=2, bs=32, lr=3e-4, Xte=d["Xt"], yte=d["yt"])
        res["probe"] = probe_summary_v2(
            probe_v2(models[variant], torch.from_numpy(d["Xva"][:256]).long()))
        rec["gain"] = g
        rec.update(res)

    elif phase == "bridge":
        d = load_cls("agnews")
        if spec.startswith("qk"):
            g, kw = 1, {"qk_norm": True}
        else:
            parts = spec.split("_")
            g, kw = int(parts[2][1:]), {"softcap": 3.0}
        m = C.build_matched(seed, [variant], vocab=12000, d_model=128,
                            n_heads=4, n_layers=2, d_ff=256, dropout=0.1,
                            max_len=64, task="classification", n_classes=4,
                            logit_gain=g, **kw)[variant]
        res = C.train_cls(m, d["Xtr"], d["ytr"], d["Xva"], d["yva"], seed,
                          epochs=2, bs=32, lr=3e-4, Xte=d["Xt"], yte=d["yt"])
        res["probe"] = probe_summary_v2(
            probe_v2(m, torch.from_numpy(d["Xva"][:256]).long()))
        rec["arm"] = spec
        rec["gain"] = g
        rec.update(res)

    elif phase in ("regime", "regime128"):
        n_heads = 4 if phase == "regime" else 1
        d = load_cls("agnews_big")
        m = C.build_matched(seed, [variant], vocab=12000, d_model=128,
                            n_heads=n_heads, n_layers=2, d_ff=256, dropout=0.1,
                            max_len=64, task="classification", n_classes=4)[variant]
        ids_probe = torch.from_numpy(d["Xva"][:256]).long()
        res = C.train_cls(m, d["Xtr"], d["ytr"], d["Xva"], d["yva"], seed,
                          epochs=8, bs=32, lr=3e-4, Xte=d["Xt"], yte=d["yt"],
                          record_curve=True,
                          probe_each_epoch=lambda mm: probe_summary_v2(probe_v2(mm, ids_probe)))
        rec.update(res)

    elif phase == "lmgain":
        g = int(spec.split("_g")[1])
        tr = np.load(f"{PROC}/wikitext2_train.npy")
        va = np.load(f"{PROC}/wikitext2_valid.npy")
        model = C.build_matched(seed, [variant], vocab=8000, d_model=96,
                                n_heads=3, n_layers=2, d_ff=192, dropout=0.1,
                                max_len=128, task="lm", logit_gain=g)[variant]
        ppl, nll = C.train_lm(model, tr, va, seed, epochs=3, bs=32, seq=128, lr=3e-4)
        res = {"ppl": ppl, "val_nll": nll,
               "probe": probe_summary_v2(
                   probe_v2(model, torch.from_numpy(va[:16 * 128]).reshape(16, 128).long()))}
        rec["gain"] = g
        rec.update(res)

    elif phase == "stage1recon":
        # Stage-1-scale AG News reconstruction (WP7): 10,000 train, seq 128,
        # batch 64, 2 epochs, full 7,600 test; per-epoch operating-point probes.
        d = load_cls("agnews_stage1")
        meta = json.load(open(f"{PROC}/agnews_stage1.meta.json"))
        vocab = meta["vocab"]
        m = C.build_matched(seed, [variant], vocab=vocab, d_model=128,
                            n_heads=4, n_layers=2, d_ff=256, dropout=0.1,
                            max_len=128, task="classification", n_classes=4)[variant]
        ids_probe = torch.from_numpy(d["Xva"][:128]).long()
        res = C.train_cls(m, d["Xtr"], d["ytr"], d["Xva"], d["yva"], seed,
                          epochs=2, bs=64, lr=3e-4, Xte=d["Xt"], yte=d["yt"],
                          record_curve=True,
                          probe_each_epoch=lambda mm: probe_summary_v2(probe_v2(mm, ids_probe)))
        rec["vocab"] = vocab
        rec.update(res)

    elif phase == "sst2ind":
        # SST-2 independent evaluation (WP8): selection val = 500 from train
        # pool; pre-registered test = evalA (436); evalB reported as held-out
        # second half. 25 seeds x 3 variants.
        d = load_cls("sst2_ind")
        m = C.build_matched(seed, [variant], vocab=1870, d_model=128,
                            n_heads=4, n_layers=2, d_ff=256, dropout=0.1,
                            max_len=64, task="classification", n_classes=2)[variant]
        res = C.train_cls(m, d["Xtr"], d["ytr"], d["Xva"], d["yva"], seed,
                          epochs=2, bs=32, lr=3e-4)
        res["testA_acc"] = C.eval_cls(m, d["Xa"], d["ya"])
        res["testB_acc"] = C.eval_cls(m, d["Xb"], d["yb"])
        rec.update({"val_acc": res["val_acc"], "test_acc": res["testA_acc"],
                    "testB_acc": res["testB_acc"]})

    else:
        raise ValueError(phase)

    rec["wall_s"] = round(time.time() - t0, 1)
    C.append_result(rec)
    return rec


def jobs_for(phase):
    J = []
    if phase == "gain":
        for s in range(1001, 1005):
            for g in (1, 2, 4, 8, 16, 32):
                for v in C.VARIANTS:
                    J.append(("gain", "agnews", v, 32, s, f"g{g}"))
    elif phase == "gain32x":
        for s in range(1005, 1009):
            for v in C.VARIANTS:
                J.append(("gain32x", "agnews", v, 32, s, "g32"))
    elif phase == "bridge":
        vmap = {"std": "standard", "dk": "dk", "temp": "temp"}
        for s in range(1001, 1005):
            for spec in ("qk_std", "qk_dk", "qk_temp", "cap3_std_g32", "cap3_dk_g32"):
                v = vmap[spec.split("_")[1]]
                J.append(("bridge", "agnews", v, 32, s, spec))
    elif phase == "regime":
        for s in range(1001, 1008):
            for v in C.VARIANTS:
                J.append(("regime", "agnews_big", v, 32, s, "big"))
    elif phase == "regime128":
        for s in range(1001, 1008):
            for v in C.VARIANTS:
                J.append(("regime128", "agnews_big", v, 128, s, "big_dk128"))
    elif phase == "lmgain":
        for s in range(1001, 1004):
            for g in (1, 4):
                for v in C.VARIANTS:
                    J.append(("lmgain", "wikitext2", v, 32, s, f"s128_g{g}"))
    elif phase == "stage1recon":
        for s in range(1001, 1026):
            for v in C.VARIANTS:
                J.append(("stage1recon", "agnews_stage1", v, 32, s, ""))
    elif phase == "sst2ind":
        for s in range(1001, 1026):
            for v in C.VARIANTS:
                J.append(("sst2ind", "sst2_ind", v, 32, s, ""))
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--max-seconds", type=float, default=100000.0)
    a = ap.parse_args()
    done = C.load_results()
    jobs = [j for j in jobs_for(a.phase) if (j[0], j[1], j[2], j[3], j[4], j[5]) not in done]
    if not jobs:
        print(f"[{a.phase}] nothing to do")
        return
    print(f"[{a.phase}] {len(jobs)} jobs, {a.procs} procs", flush=True)
    t0 = time.time()
    if a.procs <= 1:
        for j in jobs:
            if time.time() - t0 > a.max_seconds:
                break
            r = run_one(j)
            print(f"  {j[2]:>10s} seed={j[4]} -> {r.get('test_acc', r.get('ppl')):.4f}", flush=True)
    else:
        with Pool(a.procs) as p:
            outstanding = []
            n_done = 0
            for j in jobs:
                if time.time() - t0 > a.max_seconds:
                    break
                while len(outstanding) >= a.procs:
                    time.sleep(0.4)
                    for ar in list(outstanding):
                        if ar.ready():
                            r = ar.get(); n_done += 1
                            print(f"  [{n_done}] {r['variant']:>10s} seed={r['seed']} "
                                  f"spec={r['spec']} -> {r.get('test_acc', r.get('ppl')):.4f}",
                                  flush=True)
                            outstanding.remove(ar)
                outstanding.append(p.apply_async(run_one, (j,)))
            for ar in outstanding:
                r = ar.get(); n_done += 1
                print(f"  [{n_done}] {r['variant']:>10s} seed={r['seed']} "
                      f"spec={r['spec']} -> {r.get('test_acc', r.get('ppl')):.4f}", flush=True)
    print(f"[{a.phase}] finished in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
