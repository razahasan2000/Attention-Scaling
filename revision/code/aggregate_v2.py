"""Aggregate revision experiment records (results.jsonl under revision/).

Produces revision/experiments/aggregated_results/revision_aggregate.json with:
  - gain sweep: per-g corrected sigma (within-row) vs legacy, accuracy, paired stats
    (4 seeds; g=32 uses 8 seeds = 4 original + 4 additional)
  - bridge: per-arm corrected sigma_post, accuracy
  - regime/regime128: per-epoch sigma trajectories (7 seeds), final paired stats
  - lmgain: corrected sigma + ppl
  - stage1recon: Stage-1-scale accuracy + sigma (old/new) per seed
  - sst2ind: 25-seed paired stats on evalA (pre-registered test) + evalB
"""
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(REPO, "revision", "experiments", "raw_results", "results.jsonl")
OUT = os.path.join(REPO, "revision", "experiments", "aggregated_results",
                   "revision_aggregate.json")

recs = [json.loads(l) for l in open(RES)]
out = {}


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    t, p = stats.ttest_1samp(d, 0.0)
    sd = d.std(ddof=1)
    dz = d.mean() / sd if sd > 0 else 0.0
    half = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    try:
        wp = float(stats.wilcoxon(a, b)[1])
    except ValueError:
        wp = None
    se = sd / math.sqrt(n)
    m = 0.005
    p_lo = float(stats.t.sf((d.mean() + m) / se, n - 1))
    p_hi = float(stats.t.cdf((d.mean() - m) / se, n - 1))
    return {"n": n, "mean_diff": float(d.mean()), "sd_diff": float(sd),
            "t": float(t), "p": float(p), "wilcoxon_p": wp, "dz": float(dz),
            "ci95": [float(d.mean() - half), float(d.mean() + half)],
            "tost_0.5pp_p": max(p_lo, p_hi),
            "tost_equivalent": max(p_lo, p_hi) < 0.05}


def vals(phase, variant, field="test_acc", spec=None, dk=None, ds=None):
    rows = [r for r in recs if r["phase"] == phase and r["variant"] == variant
            and (spec is None or r.get("spec", "") == spec)
            and (dk is None or r.get("dk") == dk)
            and (ds is None or r.get("dataset") == ds)]
    rows.sort(key=lambda r: r["seed"])
    return [r["seed"] for r in rows], [float(r[field]) for r in rows]


# ---------------- gain sweep ----------------
gain = {}
for g in (1, 2, 4, 8, 16, 32):
    entry = {"acc": {}, "probe": {}}
    seeds_s, acc_s = vals("gain", "standard", spec=f"g{g}")
    entry["acc"]["standard"] = {"mean": float(np.mean(acc_s)), "sd": float(np.std(acc_s, ddof=1)),
                                "n": len(acc_s)}
    for v in ("dk", "temp"):
        _, acc_v = vals("gain", v, spec=f"g{g}")
        entry["acc"][v] = {"mean": float(np.mean(acc_v)), "sd": float(np.std(acc_v, ddof=1)),
                           "n": len(acc_v)}
        entry["paired_std_minus_" + v] = paired(acc_s, acc_v)
    _, accx_s = vals("gain32x", "standard", spec="g32")
    if g == 32 and accx_s:
        acc_s8 = acc_s + accx_s
        entry["acc"]["standard"]["mean8"] = float(np.mean(acc_s8))
        entry["acc"]["standard"]["n8"] = len(acc_s8)
        for v in ("dk", "temp"):
            _, acc_v = vals("gain", v, spec="g32")
            _, accx_v = vals("gain32x", v, spec="g32")
            entry["acc"][v]["mean8"] = float(np.mean(acc_v + accx_v))
            entry["paired8_std_minus_" + v] = paired(acc_s8, acc_v + accx_v)
    # probes: corrected sigma (mean over seeds; all variants share the same raw
    # logits up to divisor, so use the standard-arm probe as the operating point)
    _, rows_std = vals("gain", "standard", spec=f"g{g}")
    _, rows_std_x = vals("gain32x", "standard", spec="g32")
    rows_all = rows_std + rows_std_x if g == 32 else rows_std
    pr = [json.loads(json.dumps(r["probe"])) for r in recs
          if r["phase"] in ("gain", "gain32x") and r["variant"] == "standard"
          and r.get("spec") == f"g{g}"]
    entry["probe"]["sigma_raw_legacy"] = round(float(np.mean([p["sigma_raw"] for p in pr])), 3)
    entry["probe"]["sigma_within_row"] = round(float(np.mean([p["sigma_within_row"] for p in pr])), 3)
    entry["probe"]["entropy_own"] = round(float(np.mean([p["entropy_own"] for p in pr])), 3)
    entry["probe"]["kl_std_dk"] = round(float(np.mean([p["kl_std_dk"] for p in pr])), 5)
    entry["probe"]["n_probe_seeds"] = len(pr)
    gain[str(g)] = entry
out["gain"] = gain

# ---------------- bridge ----------------
bridge = {}
ARM_VAR = {"qk_std": "standard", "qk_dk": "dk", "qk_temp": "temp",
           "cap3_std_g32": "standard", "cap3_dk_g32": "dk"}
for spec in ARM_VAR:
    rows = [r for r in recs if r["phase"] == "bridge" and r["variant"] == ARM_VAR[spec]
            and r.get("spec", "") == spec]
    acc = [r["test_acc"] for r in rows]
    pr = [r["probe"] for r in rows]
    bridge[spec] = {"acc_mean": round(float(np.mean(acc)), 3),
                    "acc_sd": round(float(np.std(acc, ddof=1)), 3), "n": len(acc),
                    "sigma_raw_legacy": round(float(np.mean([p["sigma_raw"] for p in pr])), 3),
                    "sigma_within_row": round(float(np.mean([p["sigma_within_row"] for p in pr])), 3),
                    "sigma_post_own": round(float(np.mean([p["sigma_post_own"] for p in pr])), 3),
                    "kl_std_dk": round(float(np.mean([p["kl_std_dk"] for p in pr])), 4)}
_, acc_std = vals("bridge", "standard", spec="qk_std")
_, acc_dk = vals("bridge", "dk", spec="qk_dk")
_, acc_tp = vals("bridge", "temp", spec="qk_temp")
bridge["paired_qk_std_minus_dk"] = paired(acc_std, acc_dk)
bridge["paired_qk_std_minus_temp"] = paired(acc_std, acc_tp)
_, cap_s = vals("bridge", "standard", spec="cap3_std_g32")
_, cap_d = vals("bridge", "dk", spec="cap3_dk_g32")
bridge["paired_cap_std_minus_dk"] = paired(cap_s, cap_d)
out["bridge"] = bridge

# ---------------- regime / regime128 (7 seeds) ----------------
for phase, key in (("regime", "regime_dk32"), ("regime128", "regime_dk128")):
    entry = {"n_seeds": None, "acc_final": {}, "paired": {}, "sigma_traj": {}, "kl_traj": {}, "acc_traj": {}}
    seeds_s, acc_s = vals(phase, "standard", ds="agnews_big")
    entry["n_seeds"] = len(seeds_s)
    entry["seeds"] = seeds_s
    for v in ("dk", "temp"):
        _, acc_v = vals(phase, v, ds="agnews_big")
        entry["acc_final"][v] = {"mean": float(np.mean(acc_v)), "sd": float(np.std(acc_v, ddof=1))}
        entry["paired"]["std_minus_" + v] = paired(acc_s, acc_v)
    # per-epoch sigma trajectories from curve probes (within-row)
    for v in ("standard", "dk", "temp"):
        rows = [r for r in recs if r["phase"] == phase and r["variant"] == v
                and r.get("dataset") == "agnews_big"]
        rows.sort(key=lambda r: r["seed"])
        tr = defaultdict(list)
        for r in rows:
            for c in r.get("curve", []):
                if "probe" in c:
                    tr[c["epoch"]].append(c["probe"]["sigma_within_row"])
        entry["sigma_traj"][v] = {str(e): round(float(np.mean(x)), 3) for e, x in sorted(tr.items())}
        kl = defaultdict(list)
        for r in rows:
            for c in r.get("curve", []):
                if "probe" in c:
                    kl[c["epoch"]].append(c["probe"]["kl_std_dk"])
        entry["kl_traj"][v] = {str(e): round(float(np.mean(x)), 4) for e, x in sorted(kl.items())}
        ac = defaultdict(list)
        for r in rows:
            for c in r.get("curve", []):
                ac[c["epoch"]].append(c["test_acc"])
        entry["acc_traj"][v] = {str(e): round(float(np.mean(x)), 2) for e, x in sorted(ac.items())}
    out[key] = entry

# ---------------- lmgain ----------------
lmgain = {}
for spec in ("s128_g1", "s128_g4"):
    rows_s = [r for r in recs if r["phase"] == "lmgain" and r["variant"] == "standard"
              and r.get("spec") == spec]
    entry = {"ppl": {"standard": round(float(np.mean([r["ppl"] for r in rows_s])), 1)}}
    for v in ("dk", "temp"):
        rows_v = [r for r in recs if r["phase"] == "lmgain" and r["variant"] == v
                  and r.get("spec") == spec]
        entry["ppl"][v] = round(float(np.mean([r["ppl"] for r in rows_v])), 1)
        entry["paired_std_minus_" + v] = paired([r["ppl"] for r in rows_s], [r["ppl"] for r in rows_v])
    pr = [r["probe"] for r in recs if r["phase"] == "lmgain" and r["variant"] == "standard"
          and r.get("spec") == spec]
    entry["sigma_raw_legacy"] = round(float(np.mean([p["sigma_raw"] for p in pr])), 3)
    entry["sigma_within_row"] = round(float(np.mean([p["sigma_within_row"] for p in pr])), 3)
    entry["kl_std_dk"] = round(float(np.mean([p["kl_std_dk"] for p in pr])), 5)
    lmgain[spec] = entry
out["lmgain"] = lmgain

# ---------------- stage1recon ----------------
s1 = {"acc": {}, "sigma": {}, "n_seeds": 3}
for v in ("standard", "dk", "temp"):
    rows = [r for r in recs if r["phase"] == "stage1recon" and r["variant"] == v]
    s1["acc"][v] = {"mean": round(float(np.mean([r["test_acc"] for r in rows])), 4),
                    "sd": round(float(np.std([r["test_acc"] for r in rows], ddof=1)), 4),
                    "per_seed": {r["seed"]: round(r["test_acc"], 4) for r in rows}}
    s1["sigma"][v] = {
        "sigma_raw_legacy_ep1": round(float(np.mean([r["curve"][0]["probe"]["sigma_raw"] for r in rows])), 3),
        "sigma_raw_legacy_ep2": round(float(np.mean([r["curve"][1]["probe"]["sigma_raw"] for r in rows])), 3),
        "sigma_within_row_ep1": round(float(np.mean([r["curve"][0]["probe"]["sigma_within_row"] for r in rows])), 3),
        "sigma_within_row_ep2": round(float(np.mean([r["curve"][1]["probe"]["sigma_within_row"] for r in rows])), 3),
        "entropy_ep2": round(float(np.mean([r["curve"][1]["probe"]["entropy_own"] for r in rows])), 3),
        "kl_std_dk_ep2": round(float(np.mean([r["curve"][1]["probe"]["kl_std_dk"] for r in rows])), 4)}
_, acc_s = vals("stage1recon", "standard")
_, acc_d = vals("stage1recon", "dk")
_, acc_t = vals("stage1recon", "temp")
s1["paired_std_minus_dk"] = paired(acc_s, acc_d)
s1["paired_std_minus_temp"] = paired(acc_s, acc_t)
out["stage1recon"] = s1

# ---------------- sst2ind ----------------
ind = {"n_seeds": None, "evalA": {}, "evalB": {}, "paired": {}}
seeds_s, accA_s = zip(*[(r["seed"], r["test_acc"]) for r in sorted(
    [r for r in recs if r["phase"] == "sst2ind" and r["variant"] == "standard"],
    key=lambda r: r["seed"])])
accB_s = [r["testB_acc"] for r in sorted(
    [r for r in recs if r["phase"] == "sst2ind" and r["variant"] == "standard"],
    key=lambda r: r["seed"])]
ind["n_seeds"] = len(accA_s)
ind["evalA"]["standard"] = {"mean": float(np.mean(accA_s)), "sd": float(np.std(accA_s, ddof=1))}
ind["evalB"]["standard"] = {"mean": float(np.mean(accB_s)), "sd": float(np.std(accB_s, ddof=1))}
pv = []
for v in ("dk", "temp"):
    rows = sorted([r for r in recs if r["phase"] == "sst2ind" and r["variant"] == v],
                  key=lambda r: r["seed"])
    accA_v = [r["test_acc"] for r in rows]
    accB_v = [r["testB_acc"] for r in rows]
    ind["evalA"][v] = {"mean": float(np.mean(accA_v)), "sd": float(np.std(accA_v, ddof=1))}
    ind["evalB"][v] = {"mean": float(np.mean(accB_v)), "sd": float(np.std(accB_v, ddof=1))}
    ind["paired"]["evalA_std_minus_" + v] = paired(list(accA_s), accA_v)
    ind["paired"]["evalB_std_minus_" + v] = paired(list(accB_s), accB_v)
    pv.append(ind["paired"]["evalA_std_minus_" + v]["p"])
# Holm across the 2 evalA comparisons
pv_sorted = np.argsort(pv)
adj = [None] * len(pv)
run = 0.0
for rank, i in enumerate(pv_sorted):
    run = max(run, (len(pv) - rank) * pv[i])
    adj[i] = min(1.0, run)
for v, a in zip(("dk", "temp"), adj):
    ind["paired"]["evalA_std_minus_" + v]["p_holm"] = float(a)
out["sst2ind"] = ind

with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1)[:2500])
print("\nwritten:", OUT)
