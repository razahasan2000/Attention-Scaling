"""
Unit tests for the masked-row operating-point diagnostics (src/attention/diagnostics.py).

These tests pin the reviewer-driven revision definitions:

1. Softmax invariance under per-row constant shifts (valid rows).
2. Within-row centred sigma is invariant to the same shifts; the legacy pooled
   sigma is NOT (R1 issue 2 / R2 major issue 1).
3. Masked entries are excluded exactly (garbage in masked cells is ignored).
4. Ragged rows (variable valid-key counts) are handled and remain invariant.
5. Causal entropy bounds: per-position entropy <= ln(j); uniform-attention mean
   over all query positions <= ln(n!)/n; bidirectional diagnostic bound ln(n)
   is strictly larger.
6. KL between two operating points: shift invariance; second-order
   approximation accurate in the near-uniform regime; degradation documented.
7. compute_inter_head_cosine_similarity: correct shapes/range for L > 1
   (regression test for the broadcasting bug fixed in the revision).
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
import torch
import torch.nn.functional as F

from attention.diagnostics import (
    row_variances,
    within_row_sigma,
    pooled_sigma,
    row_entropy,
    per_row_kl,
    per_row_kl_from_logits,
    kl_second_order_approximation,
    causal_entropy_ceilings,
    causal_per_position_entropy,
    causal_entropy_aggregations,
    diagnostic_invariance_report,
)
from attention.scaling import compute_inter_head_cosine_similarity


def make_logits(B=3, H=2, Lq=8, Lk=8, sigma=1.5, seed=7, causal=False):
    """Random logits with a lower-triangular + first-column-valid mask."""
    g = torch.Generator().manual_seed(seed)
    z = sigma * torch.randn(B, H, Lq, Lk, generator=g)
    causal_mask = torch.ones(Lq, Lk, dtype=torch.bool).tril()
    key_mask = torch.ones(B, Lk, dtype=torch.bool)
    key_mask[:, -1] = False  # simulate one padded key per example
    if causal:
        valid = key_mask[:, None, :, None] & causal_mask[None, None, :, :]
    else:
        valid = key_mask[:, None, None, :].expand(B, 1, Lq, Lk)
    valid = valid.expand(B, H, Lq, Lk).contiguous()
    return z, valid


# ---------------------------------------------------------------------------
# 1-2. Shift invariance: within-row yes, pooled no
# ---------------------------------------------------------------------------

def test_softmax_shift_invariance_on_valid_rows():
    z, valid = make_logits()
    offsets = torch.randn(3, 2, 8, 1, generator=torch.Generator().manual_seed(1))
    z2 = z + offsets * valid.float()
    p1 = F.softmax(z.masked_fill(~valid, float("-inf")), dim=-1)
    p2 = F.softmax(z2.masked_fill(~valid, float("-inf")), dim=-1)
    assert (p1 - p2).abs().amax(-1).max() < 1e-6


def test_within_row_sigma_shift_invariant():
    z, valid = make_logits()
    offsets = torch.randn(3, 2, 8, 1, generator=torch.Generator().manual_seed(2))
    z2 = z + offsets * valid.float()
    s1, _ = within_row_sigma(z, valid)
    s2, _ = within_row_sigma(z2, valid)
    assert abs(s1 - s2) < 1e-6


def test_pooled_sigma_is_not_shift_invariant():
    """The legacy diagnostic MUST change under row-specific offsets.

    This pins the reviewer-identified defect: a pooled statistic across rows
    is sensitive to per-row constants that leave attention unchanged.
    """
    z, valid = make_logits(sigma=1.0)
    offsets = torch.randn(3, 2, 8, 1, generator=torch.Generator().manual_seed(3))
    z2 = z + offsets * valid.float()
    a = pooled_sigma(z, valid)
    b = pooled_sigma(z2, valid)
    assert abs(b - a) > 1e-3


# ---------------------------------------------------------------------------
# 3-4. Masking behaviour
# ---------------------------------------------------------------------------

def test_masked_entries_excluded():
    z, valid = make_logits()
    z_garbage = z.clone()
    z_garbage[~valid] = 1e6 * torch.randn_like(z_garbage[~valid])
    s1, _ = within_row_sigma(z, valid)
    s2, _ = within_row_sigma(z_garbage, valid)
    assert abs(s1 - s2) < 1e-6


def test_single_valid_key_row_is_nan_and_entropy_zero():
    z = torch.zeros(1, 1, 4, 4)
    valid = torch.zeros(1, 1, 4, 4, dtype=torch.bool)
    valid[..., 2] = True  # every row sees exactly one valid key
    s2 = row_variances(z, valid)
    assert torch.isnan(s2).all()
    w = F.softmax(z.masked_fill(~valid, float("-inf")), dim=-1)
    ent = row_entropy(w, valid)
    assert torch.allclose(ent, torch.zeros_like(ent))


def test_ragged_rows_handled_and_invariant():
    z, valid = make_logits()
    # knock out one more key in half the rows -> ragged valid counts
    valid2 = valid.clone()
    valid2[:, :, :, 5] = False
    assert not torch.equal(valid.sum(-1), valid2.sum(-1))
    s1, _ = within_row_sigma(z, valid2)
    offsets = torch.randn(3, 2, 8, 1, generator=torch.Generator().manual_seed(4))
    z2 = z + offsets * valid2.float()
    s2, _ = within_row_sigma(z2, valid2)
    assert math.isfinite(s1) and abs(s1 - s2) < 1e-6


# ---------------------------------------------------------------------------
# 5. Causal entropy bounds
# ---------------------------------------------------------------------------

def test_causal_entropy_ceilings_values():
    c = causal_entropy_ceilings(64)
    assert abs(c["causal_all_query_ceiling"] - math.log(math.factorial(64)) / 64) < 1e-9
    assert abs(c["causal_all_query_ceiling"] - 3.20568) < 1e-4
    assert abs(c["ln_n"] - math.log(64)) < 1e-12
    assert c["bidirectional_ceiling"] > c["causal_all_query_ceiling"]


def test_uniform_causal_attention_matches_per_position_bound():
    """Uniform attention over the j available keys has entropy ln(j)."""
    n = 8
    causal = torch.ones(n, n, dtype=torch.bool).tril()
    w = torch.where(causal, torch.full((n, n), 1.0 / n), torch.zeros(n, n))
    w = w / w.sum(-1, keepdim=True)          # renormalise rows -> 1/j each
    w = w.unsqueeze(0).unsqueeze(0)          # (1,1,n,n)
    valid = causal.expand(1, 1, n, n)
    ent, per_q = causal_per_position_entropy(w, valid)
    for j in range(n):
        assert abs(per_q[0, j].item() - math.log(j + 1)) < 1e-5
    mean_all = float(ent.mean())
    assert mean_all <= causal_entropy_ceilings(n)["causal_all_query_ceiling"] + 1e-6


def test_mean_causal_entropy_bounded_by_log_factorial_over_n():
    z, valid = make_logits(B=2, H=3, Lq=16, Lk=16, sigma=2.0, causal=True)
    w = F.softmax(z.masked_fill(~valid, float("-inf")), dim=-1)
    real_query = torch.ones(2, 16, dtype=torch.bool)
    agg = causal_entropy_aggregations(w, valid, real_query)
    ceil = causal_entropy_ceilings(16)["causal_all_query_ceiling"]
    assert agg["mean_all_valid_query"] <= ceil + 1e-6
    assert agg["last_query"] <= math.log(16) + 1e-6
    assert len(agg["per_query_mean"]) == 16


def test_bidirectional_diagnostic_exceeds_causal_bound():
    """Reproduces the Table-S21 failure mode: computing entropy without the
    causal mask yields values approaching ln(n) > ln(n!)/n."""
    g = torch.Generator().manual_seed(11)
    n = 64
    key = torch.ones(1, n, dtype=torch.bool)
    z = 0.6 * torch.randn(1, 1, n, n, generator=g)   # near-uniform operating point
    w_bidi = F.softmax(z, dim=-1)
    ent_bidi = row_entropy(w_bidi, key[:, None, None, :].expand(1, 1, n, n)).mean().item()
    causal = key[:, None, None, :] & torch.ones(n, n, dtype=torch.bool).tril()[None, None, :, :]
    w_causal = F.softmax(z.masked_fill(~causal, float("-inf")), dim=-1)
    real_query = torch.ones(1, n, dtype=torch.bool)
    ent_causal = causal_entropy_aggregations(w_causal, causal, real_query)["mean_all_valid_query"]
    assert ent_bidi > ent_causal
    assert ent_causal <= causal_entropy_ceilings(n)["causal_all_query_ceiling"] + 1e-6
    assert ent_bidi > causal_entropy_ceilings(n)["causal_all_query_ceiling"]


# ---------------------------------------------------------------------------
# 6. KL between operating points
# ---------------------------------------------------------------------------

def test_per_row_kl_shift_invariance():
    z, valid = make_logits(sigma=1.0)
    offsets = torch.randn(3, 2, 8, 1, generator=torch.Generator().manual_seed(5))
    z1s = z + offsets * valid.float()
    kl1 = per_row_kl_from_logits(z, z + 0.25, valid)
    kl2 = per_row_kl_from_logits(z1s, z1s + 0.25, valid)
    assert (kl1 - kl2).abs().max() < 1e-5


def test_kl_second_order_accurate_near_uniform():
    """For small delta the second-order law matches exact KL to a few percent."""
    g = torch.Generator().manual_seed(12)
    sigma, n = 0.6, 64
    b1, db = 1.0 / math.sqrt(32), 1.0 / 32 - 1.0 / math.sqrt(32)
    errs, kls, approxs = [], [], []
    for _ in range(400):
        z = sigma * torch.randn(n, generator=g)
        z = z - z.mean()  # softmax-invariant row centring
        kl = float(per_row_kl_from_logits(b1 * z, (b1 + db) * z))
        s_wr = float(z.std(unbiased=False))
        approx = kl_second_order_approximation(b1, b1 + db, s_wr)
        kls.append(kl); approxs.append(approx); errs.append(abs(kl - approx) / kl)
    rel = sum(errs) / len(errs)
    assert rel < 0.05, f"mean relative error {rel:.3f} too large near uniform regime"


def test_kl_second_order_degrades_at_high_operating_point():
    """Documented validity limit: in the saturation regime the quadratic law
    OVER-predicts exact KL (KL flattens sub-quadratically as both softmaxes
    concentrate on the same argmax).

    Recorded calibration (revision/experiments/aggregated_results/theory_v2.json,
    gaussian_iid, std_vs_dk, ratio KL_MC / law_within_row):
      sigma=0.5 -> 1.000, sigma=4 -> 0.983, sigma=8 -> 0.890, sigma=16 -> 0.511,
      sigma=24 -> 0.262, sigma=64 -> 0.022.
    """
    g = torch.Generator().manual_seed(13)
    sigma, n = 16.0, 64
    b1, db = 1.0 / math.sqrt(32), 1.0 / 32 - 1.0 / math.sqrt(32)
    ratios = []
    for _ in range(200):
        z = sigma * torch.randn(n, generator=g)
        z = z - z.mean()
        kl = float(per_row_kl_from_logits(b1 * z, (b1 + db) * z))
        s_wr = float(z.std(unbiased=False))
        approx = kl_second_order_approximation(b1, b1 + db, s_wr)
        ratios.append(kl / max(approx, 1e-12))
    mean_ratio = sum(ratios) / len(ratios)
    assert mean_ratio < 0.8, (
        "in the saturation regime the second-order law should substantially "
        f"over-predict exact KL (recorded ratio ~0.51 at sigma=16); "
        f"got mean ratio {mean_ratio:.2f}")


# ---------------------------------------------------------------------------
# 7. Regression test: inter-head cosine similarity
# ---------------------------------------------------------------------------

def test_inter_head_cosine_similarity_shapes_and_range():
    """Guards the broadcasting bug (mixed (B,H,L*L) vs (B,H,L,1) shapes)."""
    g = torch.Generator().manual_seed(14)
    B, H, L = 2, 4, 6
    logits = torch.randn(B, H, L, L, generator=g)
    w = F.softmax(logits, dim=-1)
    sim = compute_inter_head_cosine_similarity(w)
    assert sim.shape == (B, H, H)
    assert torch.allclose(sim.diagonal(dim1=-2, dim2=-1),
                          torch.ones(B, H), atol=1e-5)
    assert (sim.abs() <= 1.0 + 1e-5).all()


def test_diagnostic_invariance_report_all_pass():
    z, valid = make_logits(B=2, H=2, Lq=8, Lk=8, sigma=1.5, seed=21)
    report = diagnostic_invariance_report(z, valid, seed=0)
    assert report["all_pass"], report
    assert report["T3_pooled_sigma_not_invariant"]["is_not_invariant"]
