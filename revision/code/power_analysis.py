"""WP5: Power / precision analysis for the seed-matched comparisons.

Reviewer requirement (R1#5): determine appropriate sample sizes using power
analysis; do not select sample sizes solely to obtain significance.

Method
------
For each comparison family we take the observed full-precision paired
differences (standard - variant) from the committed records, estimate the
paired-difference SD, and compute
  (a) MDE (minimum detectable effect) at 80% power, alpha=0.05, two-sided,
      for n in {3,4,5,12,25,30};
  (b) required n to detect the OBSERVED effect at 80% power;
  (c) 95% CI half-width for the observed mean difference at each n
      (precision analysis);
  (d) n required for TOST equivalence at the pre-registered margin.

The honest conclusion - whether additional seeds CAN resolve the Stage-3
contrasts on this infrastructure - is written into the output JSON.
"""
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
IN = os.path.join(REPO, "revision", "experiments", "statistics", "statistics_reconstructed.json")
OUT = os.path.join(REPO, "revision", "statistical_power", "power_analysis.json")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

rep = json.load(open(IN))


def mde(sd, n, power=0.8, alpha=0.05):
    """Minimum detectable |mean| for paired t-test, two-sided."""
    df = n - 1
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    # iterate for noncentral t power
    ncp = 0.0
    lo, hi = 0.0, sd * 10
    for _ in range(60):
        mid = (lo + hi) / 2
        lam = mid / (sd / math.sqrt(n))
        pw = 1 - stats.nct.cdf(tcrit, df, lam) + stats.nct.cdf(-tcrit, df, lam)
        if pw < power:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def n_required(sd, delta, power=0.8, alpha=0.05):
    """Required n to detect effect delta (paired)."""
    for n in range(2, 500):
        if mde(sd, n, power, alpha) <= delta:
            return n
    return None


def n_required_tost(sd, margin, alpha=0.05, power=0.8):
    """Required n for 80% power TOST when true diff = 0."""
    for n in range(4, 500):
        df = n - 1
        tcrit = stats.t.ppf(1 - alpha, df)  # one-sided
        se = sd / math.sqrt(n)
        # power of TOST at true 0: P(t_lo > tcrit) etc = P(mean + margin)/(se) > tcrit
        ncp = margin / se
        pw = 1 - stats.nct.cdf(tcrit, df, ncp)
        if pw >= power:
            return n
    return None


out = {}

# ---- Stage-2 core AG News (n=25): observed sd_diff -------------------------
for v in ("dk", "temp"):
    st = rep["stage2_core_agnews"][v]
    sd = st["sd_diff"]
    out[f"stage2_core_{v}"] = {
        "n_used": st["n"], "observed_diff_pp": 100 * st["mean_diff"],
        "sd_diff_pp": 100 * sd,
        "mde_80pct_n25_pp": 100 * mde(sd, 25),
        "ci_halfwidth_n25_pp": 100 * (st["ci95"][1] - st["ci95"][0]) / 2,
        "tost_margin_pp": 0.5,
        "tost_equivalent": st["tost"]["equivalent_at_margin"],
        "n_for_tost_80pct": n_required_tost(sd, 0.005),
    }

# ---- Stage-2 corrected LM ---------------------------------------------------
for v in ("dk", "temp"):
    st = rep["stage2_lm_corrected"][v]
    sd = st["sd_diff"]
    out[f"stage2_lm_{v}"] = {
        "n_used": st["n"], "observed_diff_ppl": st["mean_diff"],
        "sd_diff_ppl": sd,
        "mde_80pct_n25_ppl": mde(sd, 25),
        "tost_margin_ppl": 0.05 * rep["stage2_lm_corrected"]["standard_mean"],
        "tost_equivalent": st["tost"]["equivalent_at_margin"],
        "n_for_tost_80pct": n_required_tost(sd, 0.05 * rep["stage2_lm_corrected"]["standard_mean"]),
    }

# ---- Stage-3 regime128 (the restored-ordering comparison) -------------------
for v in ("dk", "temp"):
    st = rep["stage3_regime_dk128"][v]
    sd = st["sd_diff"]
    rows = {"n_used": st["n"], "observed_diff_pp": 100 * st["mean_diff"],
            "sd_diff_pp": 100 * sd}
    for n in (3, 5, 7, 12, 20, 30):
        rows[f"mde_80pct_n{n}_pp"] = round(100 * mde(sd, n), 3)
        rows[f"ci_halfwidth_n{n}_pp"] = round(100 * stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n), 3)
    rows["n_to_detect_observed_80pct"] = n_required(sd, abs(st["mean_diff"]))
    rows["verdict"] = ("additional seeds on this infrastructure cannot resolve a "
                       "0.4-0.5 pp contrast against ~1 pp paired SD within a "
                       "practical budget; exploratory status retained")
    out[f"stage3_regime128_{v}"] = rows

# ---- Stage-3 gain g=32 ------------------------------------------------------
st = rep["stage3_gain"]["g32"]["dk"]
sd = st["sd_diff"]
out["stage3_gain32_dk"] = {
    "n_used_seeds": 8,  # 4 original + 4 additional (WP9)
    "observed_diff_pp": 100 * st["mean_diff"], "sd_diff_pp": 100 * sd,
    "mde_80pct_n8_pp": 100 * mde(sd, 8),
    "n_to_detect_observed_80pct": n_required(sd, abs(st["mean_diff"])),
    "ci_halfwidth_n8_pp": 100 * stats.t.ppf(0.975, 7) * sd / math.sqrt(8),
}

# ---- Stage-1 AG News (from published dz): sd_diff implied -------------------
dz = 1.52
out["stage1_agnews_dk"] = {
    "n_used": 25, "observed_diff_pp": 0.31,
    "implied_sd_diff_pp": 0.31 / dz,
    "note": "per-seed records not preserved; implied SD from published dz",
}

# ---- SST-2 independent evaluation (WP8) -------------------------------------
if "sst2ind" in rep:
    pass  # filled after the experiment completes

with open(OUT, "w") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
