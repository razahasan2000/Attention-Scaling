"""Automated validation of the revision's experimental outputs (R3)."""
import json
import math
import os
import sys
from collections import Counter

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "revision/experiments/validation/revision_validation.json")

res = {"checks": [], "all_pass": True}


def check(name, ok, detail):
    res["checks"].append({"check": name, "passed": bool(ok), "detail": detail})
    res["all_pass"] &= bool(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


# 1+2: records
recs = [json.loads(l) for l in open(os.path.join(REPO, "revision/experiments/raw_results/results.jsonl"))]
keys = [(r["phase"], r.get("dataset"), r.get("variant"), r.get("dk"), r.get("seed"), r.get("spec", "")) for r in recs]
check("unique record keys", len(set(keys)) == len(keys), f"{len(keys)} records, {len(set(keys))} unique")
expected = {"gain": 72, "gain32x": 12, "bridge": 20, "regime": 21, "regime128": 21,
            "lmgain": 18, "sst2ind": 75, "stage1recon": 9}
c = Counter(r["phase"] for r in recs)
check("phase seed counts", all(c[k] == v for k, v in expected.items()), str(dict(c)))

# 3: matched pairing
for ph, nvar in (("gain", 3), ("bridge", 5), ("regime", 3), ("regime128", 3),
                 ("lmgain", 3), ("sst2ind", 3), ("stage1recon", 3)):
    specs = set(r.get("spec", "") for r in recs if r["phase"] == ph)
    ok = True
    for s in specs:
        seeds_by_var = {}
        for r in recs:
            if r["phase"] == ph and r.get("spec", "") == s:
                seeds_by_var.setdefault(r["variant"], set()).add(r["seed"])
        sets = list(seeds_by_var.values())
        if len(sets) > 1 and any(s2 != sets[0] for s2 in sets):
            ok = False
    check(f"matched seeds in {ph}", ok, f"{len(specs)} specs")

# 4: direction convention in aggregates
agg = json.load(open(os.path.join(REPO, "revision/experiments/aggregated_results/revision_aggregate.json")))
g32 = agg["gain"]["32"]["paired8_std_minus_dk"]
check("direction: g32 std-minus-dk negative (std worse at high gain)",
      g32["mean_diff"] < 0, f"{g32['mean_diff']:.4f}")

# 11: numerical validity
def finite(o):
    if isinstance(o, float):
        return math.isfinite(o)
    if isinstance(o, dict):
        return all(finite(v) for v in o.values())
    if isinstance(o, list):
        return all(finite(v) for v in o)
    return True
check("aggregate JSON finite", finite(agg), "no NaN/inf")

# 14: original records preserved
orig = [json.loads(l) for l in open(os.path.join(REPO, "results", "results.jsonl"))]
check("original results.jsonl untouched (467)", len(orig) == 467, f"{len(orig)} records")

# 15: probes carry both sigmas
probed = [r for r in recs if "probe" in r]
ok = all(("sigma_raw" in r["probe"] and "sigma_within_row" in r["probe"]) for r in probed)
check("v2 probes carry legacy + within-row sigma", ok, f"{len(probed)} probed records")

# 5: Holm spot-check (SST-2)
hol = json.load(open(os.path.join(REPO, "revision/experiments/statistics/statistics_reconstructed.json")))
s2 = hol["stage1_audit"]["sst2_holm_recomputed"]
check("SST-2 Holm = 1.000/1.000", s2["holm_correct"] == [1.0, 1.0], str(s2["holm_correct"]))

with open(OUT, "w") as f:
    json.dump(res, f, indent=1)
print("\nALL PASS:", res["all_pass"])
sys.exit(0 if res["all_pass"] else 1)
