"""Manuscript-facing statistics: Holm families, TOST, and final tables for the
revised text. Consumes statistics_reconstructed.json + revision_aggregate.json
and emits revised_tables.json (the authoritative numbers for the revision)."""
import json
import os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
AGG = json.load(open(os.path.join(REPO, "revision/experiments/aggregated_results/revision_aggregate.json")))
STATS = json.load(open(os.path.join(REPO, "revision/experiments/statistics/statistics_reconstructed.json")))
OUT = os.path.join(REPO, "revision/experiments/statistics/revised_tables.json")


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


out = {}

# ---- Stage-3 gain family: 12 comparisons (6 gains x 2 pairs), n=4; g=32 uses n=8
fam = []
rows = {}
for g in ("1", "2", "4", "8", "16", "32"):
    e = AGG["gain"][g]
    for v in ("dk", "temp"):
        pr = e.get(f"paired8_std_minus_{v}") if (g == "32") else e[f"paired_std_minus_{v}"]
        rows[(g, v)] = pr
        fam.append(pr["p"])
adj = holm(fam)
i = 0
for g in ("1", "2", "4", "8", "16", "32"):
    for v in ("dk", "temp"):
        rows[(g, v)]["p_holm_12"] = float(adj[i]); i += 1
out["gain_family"] = {f"g{g}_{v}": rows[(g, v)] for g in ("1", "2", "4", "8", "16", "32")
                      for v in ("dk", "temp")}

# ---- regime128 family: 2 comparisons, n=7
fam2 = [AGG["regime_dk128"]["paired"]["std_minus_dk"]["p"],
        AGG["regime_dk128"]["paired"]["std_minus_temp"]["p"]]
adj2 = holm(fam2)
AGG["regime_dk128"]["paired"]["std_minus_dk"]["p_holm"] = float(adj2[0])
AGG["regime_dk128"]["paired"]["std_minus_temp"]["p_holm"] = float(adj2[1])
out["regime128_family"] = AGG["regime_dk128"]["paired"]

# ---- regime dk32 family (null), n=7
fam3 = [AGG["regime_dk32"]["paired"]["std_minus_dk"]["p"],
        AGG["regime_dk32"]["paired"]["std_minus_temp"]["p"]]
adj3 = holm(fam3)
AGG["regime_dk32"]["paired"]["std_minus_dk"]["p_holm"] = float(adj3[0])
AGG["regime_dk32"]["paired"]["std_minus_temp"]["p_holm"] = float(adj3[1])
out["regime_family"] = AGG["regime_dk32"]["paired"]

# ---- Stage-2 core / LM / grid / conv: Holm within each 2-comparison family
for key, sub in (("stage2_core_agnews", ("dk", "temp")),
                 ("stage2_lm_corrected", ("dk", "temp"))):
    ps = [STATS[key][v]["p_raw"] for v in sub]
    a = holm(ps)
    for v, aa in zip(sub, a):
        STATS[key][v]["p_holm_recomputed"] = float(aa)
out["stage2_core"] = {v: STATS["stage2_core_agnews"][v] for v in sub}
out["stage2_lm"] = {v: STATS["stage2_lm_corrected"][v] for v in ("dk", "temp")}

# ---- sst2ind: evalA family Holm (2 comparisons) already done in aggregate; keep
out["sst2ind"] = AGG["sst2ind"]
out["bridge"] = AGG["bridge"]
out["stage1recon"] = AGG["stage1recon"]
out["lmgain"] = AGG["lmgain"]
out["regime_dk32"] = AGG["regime_dk32"]
out["regime_dk128"] = AGG["regime_dk128"]
out["gain_probe"] = {g: AGG["gain"][g]["probe"] for g in AGG["gain"]}
out["gain_acc"] = {g: {"standard": AGG["gain"][g]["acc"]["standard"],
                       "dk": AGG["gain"][g]["acc"]["dk"],
                       "temp": AGG["gain"][g]["acc"]["temp"]} for g in AGG["gain"]}

with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print("Holm gain family (n=4; g32 n=8):")
for k, v in out["gain_family"].items():
    print(f"  {k}: diff={100*v['mean_diff']:+.2f}pp p={v['p']:.4f} pHolm={v['p_holm_12']:.3f} "
          f"{'*' if v['p_holm_12']<0.05 else ''}")
print("regime128 family (n=7):")
for k, v in out["regime128_family"].items():
    print(f"  {k}: diff={100*v['mean_diff']:+.2f}pp p={v['p']:.4f} pHolm={v['p_holm']:.3f} "
          f"wilcoxon={v['wilcoxon_p']}")
print("regime dk32 family (n=7):")
for k, v in out["regime_family"].items():
    print(f"  {k}: diff={100*v['mean_diff']:+.2f}pp p={v['p']:.3f} pHolm={v['p_holm']:.3f}")
print("written", OUT)
