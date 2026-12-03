"""Masked-row operating-point diagnostics (reviewer-driven revision, WP2/WP3).

This module turns the revision's validated diagnostic definitions into
first-class repository code. All functions are pure ``torch`` and operate on
a raw logit tensor plus a boolean validity mask, so they can be applied to
any stage of the attention pipeline (raw QK logits, scaled logits, or
attention weights).

Definitions (per attention row r = valid key set for query i, head h, layer l):
  centred row variance   s2_row = mean_{j in r} (z_ij - mean_{j' in r} z_ij')^2
  within-row diagnostic  sigma_wr^2 = weighted mean over rows of s2_row
  legacy pooled          sigma_pooled = std over ALL valid (or all) entries

Invariance contract (the reason the within-row diagnostic exists):
  softmax is invariant to z_ij -> z_ij + c_row for any per-row constant c_row;
  ``row_variances`` / ``within_row_sigma`` / ``per_row_kl_from_logits`` are
  invariant to the same transform; ``pooled_sigma`` is NOT, because a pooled
  statistic mixes rows measured against a common origin.

Entropy ceilings (reviewer-driven revision, WP3). For a causal row of length
n over valid keys, query position j (1-indexed) attends to exactly j keys, so
its attention entropy is bounded by ln(j). Averaged uniformly over all query
positions the bound is ln(n!)/n (== mean of ln(1..n)); the final query
position alone is bounded by ln(n). A bidirectional (non-causal) diagnostic
on the same tensor is bounded by ln(n), which is strictly larger -- computing
entropy under ``causal=False`` for a causally-trained model therefore
overstates causal entropy (this is the documented source of the Table-S21
anomaly of ~4.15 nats versus the ~3.206 nat causal bound at n = 64).

KL approximation (reviewer-driven revision, WP6). For two inverse scales
b1, b2 applied to one row of logits z, with delta = b2 - b1,

    KL(P_b1 || P_b2) = 0.5 * delta^2 * Var_{P_b1}[z] - delta^3/6 * kappa3 + ...

where Var_{P_b1}[z] is the softmax-weighted variance of the row under the
FIRST softmax and kappa3 its central third moment. To second order and in
the near-uniform regime (b*sigma << 1), Var_{P_b1}[z] -> the within-row
centred variance, giving the manuscript's law

    KL ~= 0.5 * (b1 - b2)^2 * sigma_wr^2 ,

with sigma_wr^2 = sigma^2 (1 - 1/n) exactly for iid rows (E over rows). The
approximation is LOCAL: it degrades as b*sigma approaches 1 (softmax
saturation) and its leading residual is the cubic term above.
"""

import math
from math import lgamma

import torch

__all__ = [
    "row_variances",
    "within_row_sigma",
    "pooled_sigma",
    "row_entropy",
    "per_row_kl",
    "per_row_kl_from_logits",
    "kl_second_order_approximation",
    "causal_entropy_ceilings",
    "causal_per_position_entropy",
    "causal_entropy_aggregations",
    "diagnostic_invariance_report",
]


# ---------------------------------------------------------------------------
# Within-row (reviewer-required) vs pooled (legacy) logit dispersion
# ---------------------------------------------------------------------------

def row_variances(z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-row variance of valid logits, centred by the within-row mean.

    Args:
        z: ``(B, H, Lq, Lk)`` raw logits (or any tensor to probe).
        valid: broadcastable boolean/int mask, ``1`` = valid key position for
            that row.

    Returns:
        ``(B, H, Lq)`` within-row variances. Rows with fewer than 2 valid
        keys return ``NaN`` (a real causal+padding row always keeps the
        diagonal open, so this only triggers on malformed inputs).
    """
    z = z.float()
    m = valid.to(torch.bool)
    n = m.sum(-1, keepdim=True).clamp(min=1)               # (B,H,Lq,1)
    z_masked = torch.where(m, z, torch.zeros_like(z))
    mean = z_masked.sum(-1, keepdim=True) / n
    zc = torch.where(m, z - mean, torch.zeros_like(z))
    s2 = (zc ** 2).sum(-1) / n.squeeze(-1)
    return torch.where(n.squeeze(-1) >= 2, s2, torch.full_like(s2, float("nan")))


def within_row_sigma(z: torch.Tensor, valid: torch.Tensor,
                     row_weights: torch.Tensor = None):
    """Aggregated within-row sigma: sqrt of the weighted mean of row variances.

    ``row_weights``: optional ``(B, H, Lq)`` weights (e.g. real-query
    indicator). Default: uniform over all rows with a valid variance.

    Returns:
        ``(sigma, variance)`` as floats.
    """
    s2 = row_variances(z, valid)
    if row_weights is None:
        w = torch.isfinite(s2).float()
    else:
        w = row_weights.float() * torch.isfinite(s2).float()
    denom = w.sum().clamp(min=1.0)
    var = float((torch.nan_to_num(s2) * w).sum() / denom)
    return math.sqrt(max(var, 0.0)), var


def pooled_sigma(z: torch.Tensor, valid: torch.Tensor = None) -> float:
    """Legacy pooled std over all entries (``valid=None``) or valid entries.

    NOTE: this statistic is NOT invariant to per-row constant offsets and is
    retained only for comparison against the legacy diagnostic.
    """
    if valid is None:
        return float(z.float().std().item())
    m = valid.to(torch.bool)
    zf = z.float()
    if m.shape != zf.shape:
        m = m.expand_as(zf)
    return float(zf[m].std().item())


# ---------------------------------------------------------------------------
# Attention-weight entropy (mask-aware)
# ---------------------------------------------------------------------------

def row_entropy(w: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Per-row entropy of attention weights over valid keys: ``(B, H, Lq)``.

    Rows with no valid key at all return 0 nats by convention.
    """
    w = w.float().clamp(min=1e-12)
    ent = -(w * w.log()).sum(-1)
    return torch.where(valid.to(torch.bool).any(-1), ent, torch.zeros_like(ent))


def causal_per_position_entropy(w: torch.Tensor, valid: torch.Tensor):
    """Entropy of each query row plus its head-mean: ``(B, Lq)`` and ``(Lq,)``.

    Args:
        w: ``(B, H, Lq, Lk)`` attention weights.
        valid: ``(B, 1, Lq, Lk)`` or broadcastable validity mask (causal AND
            padding).

    Returns:
        ``(per_row (B, H, Lq), per_query_mean (B, Lq))``.
    """
    ent = row_entropy(w, valid)                            # (B, H, Lq)
    return ent, ent.mean(1)


def causal_entropy_aggregations(w: torch.Tensor, valid: torch.Tensor,
                                real_query: torch.Tensor) -> dict:
    """Explicit, documented entropy aggregation procedures (S21 convention).

    Args:
        w: ``(B, H, Lq, Lk)`` attention weights computed under the model's own
            causal+padding mask.
        valid: matching validity mask over keys.
        real_query: ``(B, Lq)`` boolean mask of real (non-padding) query
            positions.

    Returns:
        Dict with four named aggregations:
          ``mean_all_valid_query``  -- mean over batches of the per-row mean
             entropy over real query positions (the committed S21 convention);
          ``pooled_valid_entries``  -- mean over all (batch, head, real-query)
             triples;
          ``last_query``            -- entropy of the final real query row
             (mean over heads and batches);
          ``per_query_mean``        -- ``(Lq,)`` mean over heads/batches.
    """
    ent = row_entropy(w, valid)                            # (B, H, Lq)
    rq = real_query[:, None, :].to(torch.bool)             # (B, 1, Lq)
    key = real_query.float()
    denom = key.sum(1, keepdim=True).clamp(min=1.0)
    per_row_mean = (ent * key.unsqueeze(1)).sum(2) / denom.unsqueeze(1)
    mean_all = float(per_row_mean.mean().item())
    pooled = float(ent[rq.expand_as(ent)].mean().item())
    n_real = real_query.float().sum(-1).clamp(min=1).long() - 1
    last = float(ent[torch.arange(ent.size(0)), :, n_real].mean().item())
    per_q = ent.mean(1)                                    # (B, Lq)
    return {"mean_all_valid_query": round(mean_all, 4),
            "pooled_valid_entries": round(pooled, 4),
            "last_query": round(last, 4),
            "per_query_mean": [round(v, 4) for v in per_q.mean(0).tolist()]}


def causal_entropy_ceilings(n: int) -> dict:
    """Exact entropy ceilings for a causal row of length ``n`` (nats).

    Returns ``ln(n)``, ``ln(n!)`` (via ``lgamma``), the uniform causal bound
    ``ln(n!)/n`` (mean of ln(1..n)) and the bidirectional bound ``ln(n)``.
    """
    log_fact = lgamma(n + 1)
    return {"n": n,
            "ln_n": math.log(n),
            "log_factorial_n": log_fact,
            "causal_all_query_ceiling": log_fact / n,
            "causal_all_query_ceiling_formula": "ln(n!)/n",
            "bidirectional_ceiling": math.log(n)}


# ---------------------------------------------------------------------------
# KL between two operating points on the same logits
# ---------------------------------------------------------------------------

def per_row_kl(p: torch.Tensor, q: torch.Tensor, valid: torch.Tensor = None):
    """KL(p || q) restricted to valid keys, per row: ``(B, H, Lq)`` nats."""
    eps = 1e-12
    p = p.float().clamp(min=eps)
    q = q.float().clamp(min=eps)
    kl = (p * (p.log() - q.log())).sum(-1)
    if valid is not None:
        # Rows with no valid keys are excluded by the caller upstream; here we
        # simply zero them to keep shapes stable.
        kl = torch.where(valid.to(torch.bool).any(-1), kl, torch.zeros_like(kl))
    return kl


def per_row_kl_from_logits(z1: torch.Tensor, z2: torch.Tensor,
                           valid: torch.Tensor = None) -> torch.Tensor:
    """Exact per-row KL(softmax(z1) || softmax(z2)) over valid keys.

    Numerically stable (log-sum-exp). Invariant to per-row constant offsets
    applied to either tensor.
    """
    z1 = z1.float()
    z2 = z2.float()

    def log_softmax_row(z):
        if valid is None:
            return torch.log_softmax(z, dim=-1)
        m = valid.to(torch.bool)
        neg = torch.finfo(z.dtype).min
        z_masked = torch.where(m, z, torch.full_like(z, neg))
        return torch.log_softmax(z_masked, dim=-1)

    lp1, lp2 = log_softmax_row(z1), log_softmax_row(z2)
    p1 = lp1.exp().clamp(min=1e-12)
    kl = (p1 * (lp1 - lp2)).sum(-1)
    if valid is not None:
        kl = torch.where(valid.to(torch.bool).any(-1), kl, torch.zeros_like(kl))
    return kl


def kl_second_order_approximation(b1: float, b2: float, sigma_wr: float) -> float:
    """Manuscript law: ``KL ~= 0.5 * (b1 - b2)^2 * sigma_wr^2`` (nats).

    ``sigma_wr`` is the within-row centred logit std measured at the probe
    operating point. For iid rows of std ``sigma`` and length ``n``,
    ``sigma_wr^2 = sigma^2 (1 - 1/n)`` exactly (expectation over rows), which
    recovers the paper's raw form ``0.5 (b1-b2)^2 sigma^2 (1 - 1/n)``.

    Validity: local, near-uniform regime (``b * sigma << 1``); the leading
    residual is ``-delta^3/6 * kappa3`` and grows once ``b*sigma`` approaches
    the saturation region.
    """
    return 0.5 * (b1 - b2) ** 2 * sigma_wr ** 2


# ---------------------------------------------------------------------------
# Automatic invariance self-test (reviewer requirement, R1-issue2/R2-issue1)
# ---------------------------------------------------------------------------

def diagnostic_invariance_report(z: torch.Tensor, valid: torch.Tensor,
                                 seed: int = 0) -> dict:
    """Run the softmax/diagnostic invariance suite on a real logit tensor.

    Checks (mirroring revision/code/test_diagnostic_invariance.py):
      T1 softmax invariance under per-row constant shift;
      T2 within-row sigma invariance under per-row constant shift;
      T3 pooled sigma sensitivity to row-specific offsets (expected NOT
         invariant -- this is the documented legacy-diagnostic failure);
      T4 within-row diagnostic unaffected by garbage in masked cells;
      T5 ragged rows handled and still shift-invariant;
      T6 per-row KL invariant under row-wise constant shift.

    Returns a dict of per-test booleans plus ``all_pass``.
    """
    g = torch.Generator().manual_seed(seed)
    B, H, Lq, Lk = z.shape
    m = valid.to(torch.bool)
    # Row-specific offsets applied at valid positions only.
    offsets = torch.randn(B, H, Lq, 1, generator=g)
    z_shift = z + offsets * m.float()

    p1 = torch.softmax(torch.where(m, z, torch.full_like(z, float("-inf"))), -1)
    p2 = torch.softmax(torch.where(m, z_shift, torch.full_like(z_shift, float("-inf"))), -1)
    ok_rows = m.any(-1)
    t1 = bool(((p1 - p2).abs().amax(-1)[ok_rows] < 1e-5).all()) if ok_rows.any() else True

    s1, _ = within_row_sigma(z, m)
    s2, _ = within_row_sigma(z_shift, m)
    t2 = abs(s1 - s2) < 1e-6

    pooled_a = pooled_sigma(z, m)
    z3 = z + torch.where(m, torch.randn(B, H, Lq, 1, generator=g) * m.float(),
                         torch.zeros_like(z))
    pooled_b = pooled_sigma(z3, m)
    t3 = {"pooled_before": round(pooled_a, 6),
          "pooled_after_row_offsets": round(pooled_b, 6),
          "relative_change_pct": round(100 * abs(pooled_b - pooled_a) / max(pooled_a, 1e-12), 2),
          "is_not_invariant": abs(pooled_b - pooled_a) > 1e-6}

    z_garbage = z.clone()
    garbage = torch.randn(z.shape, generator=g) * 1e3
    z_garbage[~m] = garbage[~m]
    s_garbage, _ = within_row_sigma(z_garbage, m)
    t4 = abs(s_garbage - s1) < 1e-6

    # Ragged validity: knock out the last valid key of some rows.
    valid_ragged = m.clone()
    last_idx = m.float().cumsum(-1).argmax(-1, keepdim=True)
    b_idx = torch.arange(B).view(B, 1, 1, 1)
    h_idx = torch.arange(H).view(1, H, 1, 1)
    q_idx = torch.arange(Lq).view(1, 1, Lq, 1)
    valid_ragged[b_idx, h_idx, q_idx, last_idx] = False
    s_r, _ = within_row_sigma(z, valid_ragged)
    s_r2, _ = within_row_sigma(z_shift, valid_ragged)
    t5 = bool(math.isfinite(s_r)) and abs(s_r - s_r2) < 1e-6

    kl1 = per_row_kl_from_logits(z, z + 0.25, valid_ragged)
    kl2 = per_row_kl_from_logits(z_shift, z_shift + 0.25, valid_ragged)
    t6 = bool(((kl1 - kl2).abs()[valid_ragged.any(-1)] < 1e-5).all()) if ok_rows.any() else True

    tests = {"T1_softmax_shift_invariance": t1,
             "T2_within_row_sigma_shift_invariance": t2,
             "T3_pooled_sigma_not_invariant": t3,
             "T4_masked_entries_excluded": t4,
             "T5_ragged_rows_handled_and_invariant": t5,
             "T6_per_row_kl_shift_invariance": t6}
    tests["all_pass"] = bool(t1 and t2 and t4 and t5 and t6
                             and t3["is_not_invariant"])
    return tests
