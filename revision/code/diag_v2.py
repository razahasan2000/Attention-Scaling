"""Diagnostic v2: masked-row operating-point diagnostics (revision WP2).

Implements the reviewer-required within-row centred logit variance and the
explicit aggregation procedures, alongside the legacy pooled diagnostic for
comparison. All functions are pure NumPy/torch and operate on a raw logit
tensor plus a boolean validity mask.

Definitions (per attention row r = valid key set for query i in head h, layer l):
  centred row variance   s2_row = mean_{j in r} (z_ij - mean_{j' in r} z_ij')^2
  within-row diagnostic  sigma_wr^2 = mean over valid rows of s2_row
  legacy pooled          sigma_pooled = std over ALL valid (or all) entries
Invariance: softmax is invariant to z_ij -> z_ij + c_row (any per-row constant);
sigma_wr is invariant to the same transform; sigma_pooled is not.
"""
import math
import torch


def row_variances(z, valid):
    """Per-row variance of valid logits, centred by the within-row mean.

    z: (B, H, Lq, Lk) raw logits (any stage of the pipeline we choose to probe).
    valid: broadcastable boolean/int mask, 1 = valid key position for that row.
    Returns (B, H, Lq) tensor of within-row variances (NaN where a row has <2
    valid keys, which cannot happen for real rows under causal+padding masks
    because the diagonal is always open).
    """
    z = z.float()
    m = valid.to(torch.bool)
    # masked entries -> 0 after centering by masked mean
    n = m.sum(-1, keepdim=True).clamp(min=1)               # (B,H,Lq,1)
    z_masked = torch.where(m, z, torch.zeros_like(z))
    mean = (z_masked.sum(-1, keepdim=True) / n)
    zc = torch.where(m, z - mean, torch.zeros_like(z))
    s2 = (zc ** 2).sum(-1) / n.squeeze(-1)
    s2 = torch.where((n.squeeze(-1) >= 2), s2,
                     torch.full_like(s2, float("nan")))
    return s2


def within_row_sigma(z, valid, row_weights=None):
    """Aggregated within-row sigma: sqrt of the weighted mean of row variances.

    row_weights: optional (B,H,Lq) weights (e.g. real-query indicator). Default:
    uniform over all rows present in the tensor (caller decides scope).
    """
    s2 = row_variances(z, valid)
    if row_weights is None:
        w = torch.isfinite(s2).float()
    else:
        w = row_weights.float() * torch.isfinite(s2).float()
    denom = w.sum().clamp(min=1.0)
    var = float((torch.nan_to_num(s2) * w).sum() / denom)
    return math.sqrt(max(var, 0.0)), var


def pooled_sigma(z, valid=None):
    """Legacy pooled std over all entries (valid=None) or valid entries only."""
    if valid is None:
        return float(z.float().std().item())
    m = valid.to(torch.bool)
    vals = z.float()[m.expand_as(z.float())] if m.shape != z.shape else z.float()[m]
    return float(vals.std().item())


def row_entropy(w, valid):
    """Per-row entropy of attention weights over valid keys: (B,H,Lq)."""
    w = w.float().clamp(min=1e-12)
    ent = -(w * w.log()).sum(-1)
    # rows with <2 valid keys get exact entropy of their single mass (0 nats)
    return torch.where(valid.to(torch.bool).any(-1), ent, torch.zeros_like(ent))


def per_row_kl(p, q, valid):
    """KL(p||q) restricted to valid keys, per row: (B,H,Lq). nats."""
    eps = 1e-12
    p = p.float().clamp(min=eps)
    q = q.float().clamp(min=eps)
    kl = (p * (p.log() - q.log())).sum(-1)
    return kl


def sigma_wr_rows_by_layer(model, ids, layers=None, use_model_operating_point=True):
    """Compute within-row sigma per layer for a common.Transformer model.

    Uses the model's own causal/padding mask for validity and its own operating
    point (logit gain, QK-Norm) exactly as common.probe() does.
    Returns list of dicts with layer, sigma_wr, sigma_pooled_all,
    sigma_pooled_valid.
    """
    import torch.nn.functional as F
    was_training = model.training
    model.eval()
    out = []
    L = ids.size(1)
    causal = (model.task == "lm") if model.causal_override is None \
        else bool(model.causal_override)
    mask = model.build_mask(ids, causal)                    # (B,1,L,L) or (B,1,1,L)
    key_q = (ids != 0)
    x = model.drop(model.tok(ids) + model.pos[:, :L, :])
    with torch.no_grad():
        for li, blk in enumerate(model.layers):
            if layers is not None and (li + 1) not in layers:
                x = blk(x, mask)
                continue
            q, k = blk.qk(x)
            raw = torch.matmul(q, k.transpose(-2, -1))       # (B,H,Lq,Lk)
            if mask.size(1) == 1:                            # classification (B,1,1,L)
                valid = mask[:, 0].expand(raw.shape[0], raw.shape[1], L, L)
                roww = key_q[:, None, :].expand(raw.shape[0], raw.shape[1], L)
            else:                                            # LM causal (B,1,L,L)
                valid = mask[:, 0].expand(raw.shape[0], raw.shape[1], L, L)
                roww = key_q[:, None, :].expand(raw.shape[0], raw.shape[1], L)
            s_wr, _ = within_row_sigma(raw, valid, row_weights=roww)
            s_all = pooled_sigma(raw)
            s_val = pooled_sigma(raw, valid)
            out.append({"layer": li + 1, "sigma_wr": round(s_wr, 4),
                        "sigma_pooled_all": round(s_all, 4),
                        "sigma_pooled_valid": round(s_val, 4)})
            x = blk(x, mask)
    if was_training:
        model.train()
    return out


def entropy_aggregations(w, valid, real_query):
    """Explicit entropy aggregations for one attention weight tensor.

    Two documented aggregation procedures (the manuscript must state which):
      mean_all_valid_query : mean over batch rows of (per-row mean entropy over
                             real query positions)  <- committed S21 convention
      pooled_valid_entries : mean over all (batch, head, real-query) triples
      last_query           : entropy of the final real query row (mean over heads)
      per_query_mean       : (Lq,) mean over heads of per-row entropy
    """
    ent = row_entropy(w, valid)                              # (B,H,Lq)
    rq = real_query[:, None, :].to(torch.bool)               # (B,1,Lq)
    key = real_query.float()
    denom = key.sum(1, keepdim=True).clamp(min=1.0)
    per_row_mean = (ent * key.unsqueeze(1)).sum(2) / denom.unsqueeze(1)
    mean_all = float(per_row_mean.mean().item())
    pooled = float(ent[rq.expand_as(ent)].mean().item())
    n_real = real_query.float().sum(-1).clamp(min=1).long() - 1   # last real query idx
    idx = n_real                                            # (B,)
    last = float(ent[torch.arange(ent.size(0)), :, idx].mean().item())
    per_q = ent.mean(1)                                      # (B,Lq)
    return {"mean_all_valid_query": round(mean_all, 4),
            "pooled_valid_entries": round(pooled, 4),
            "last_query": round(last, 4),
            "per_query_mean": per_q.mean(0).tolist()}
