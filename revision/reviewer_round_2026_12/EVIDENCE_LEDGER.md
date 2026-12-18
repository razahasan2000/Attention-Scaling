# Reviewer round (13 and 18 December 2026): evidence and correction ledger

Repository examined: `razahasan2000/Attention-Scaling`, baseline `main` at commit `f23e8655904c8befba5b409e9d157bb476b541cf` (10 December 2026). Source documents supplied by the authors: 31-page manuscript, 38-page supplement, Reviewer 1 (13 December), Reviewer 2 (18 December).

**Status: retrospective baseline issue ledger.** See EXECUTION_STATUS.md for completed evidence and remaining scientific limitations. The baseline public repository does not contain `revision/experiments/raw_results/results.jsonl`, although the supplementary reproduction instructions refer to it. The existing `revision/experiments/validation/revision_validation.json` reports 248 records; this is a *historical validation report*, not a substitute for the absent records. The Stage-1 per-seed records/checkpoints are acknowledged as missing. Do not assert reproduction or statistical confirmation until these files are supplied or experiments are rerun.

| Reviewer item | Evidence on public main | Problem | Required resolution |
|---|---|---|---|
| R1.1 Stage-1 AG News | Manuscript 91.23% standard and +0.31 pp advantage; reconstructed 87.59%, ~+0.01 pp; Stage-1 per-seed records absent | Original primary result cannot be independently audited | Independently rerun frozen Stage-1 protocol at 25 matched seeds (3 divisors), archive initial seeds, code/data hashes, split indices, per-seed outcomes and logs; otherwise demote Stage-1 claims from core contribution |
| R1.2 Taylor cubic | `revision/code/theory_v2.py` and Supplement S17 use **negative** cubic coefficient | Expanding `KL(P_b1||P_(b1+delta))` around b1 yields **positive** delta^3 kappa3/6 | Correct derivation, numeric verification and text; KL predicts attention-distribution sensitivity, not sign or magnitude of downstream accuracy |
| R1.3 GPT-2 within-row | `results/frontier_gpt2.json` preserves historical per-layer diagnostics; `revision/code/frontier_gpt2_v2.py` attempts a corrected probe | Corrected probe output file not on main. Existing script hooks attention block output as if it were q,k,v and changes `.scale`, which may not affect HuggingFace GPT-2 implementations | Recompute with a verified intervention and per-valid-row centered variance; test that intervention measurably changes attention weights; publish raw per-layer results |
| R1.4 statistics | `results/stage3_operatingpoint.json` gain-32 original **4-seed** standard-minus-dk dz = -1.759; manuscript cites extended **8-seed** dz=-2.07 | Distinct analysis sets conflated; 8-seed data absent publicly | Publish all per-seed records, 4- and 8-seed tables separately, CI/Wilcoxon/Holm/TOST with family definitions; identify the 8-seed addition as follow-up/exploratory unless prospectively specified |
| R1.5 soft-cap | `results/stage3_operatingpoint.json` `bridge.cap3_std_g32.acc=76.812`, `bridge.cap3_dk_g32.acc=78.212` | Exactly matches gain-32 values in same file. Reviewer reports manuscript says 76.88/78.58 and supplement 76.81/78.21 | Verify whether bridge outputs were independently executed or copied, publish source run IDs, configuration hashes, seeds and per-seed metrics. Do **not** claim independent soft-cap effect until verified |
| R1.6 consistency | Public README still defines operating point by pooled raw sigma and i.i.d. form, unlike final manuscript's within-row diagnostic | Documentation contradicts paper; supplement includes `[VERIFY ...]` tokens | Update README, correct sign and scaling direction, audit all tables/figures/captions, remove placeholders only after verified measurements |
| R2 | Reviewer 2 explicitly has no remaining substantive requests | None | Thank reviewer; preserve substantive cautions |

## Additional independently observable issues
- The public branch contains a `revision/code/runner_v2.py` that expects datasets in `data/processed` and a follow-up record archive; the latter is not published. Exact historical checkpoint reproduction remains blocked. The independent 25-seed reconstruction has completed and archived its own inputs and splits.
- The repository `results/stage3_operatingpoint.json` contains a `frontier.gpt2.error` entry describing a prior failed call, while a separate `results/frontier_gpt2.json` contains a GPT-2 evaluation summary. Keep both provenance trails distinct.
- `revision/code/stats_reconstruct.py` expects `data/results/results.jsonl` unless `AS_LIVE_ROOT` is configured; the current repository stores baseline records under `results/results.jsonl`. This must be addressed in a reproducibility environment.
- The correct third-order coefficient is **positive**. Write `A(b)=log(sum_j exp(b z_j))`, then `KL(P_b||P_(b+d))=A(b+d)-A(b)-d A'(b)=d² A''(b)/2+d³ A'''(b)/6+O(d⁴)`, where `A''=Var_P(z)` and `A'''=E_P[(z-E_P z)^3]`. This is exact for a fixed logit row and sufficiently small d.

## Experiment-first plan and acceptance gates
1. **Stage-1 replication (critical)**: 25 matched seeds × 3 variants = 75 fresh runs at documented full Stage-1 settings. Keep model initialisation and data order hashes; retain complete JSONL and immutable setup metadata; report means, paired CI, effect sizes, exact p-values and equivalence checks. A three-seed reconstruction is not adequate to establish the historical +0.31 pp result.
2. **GPT-2 and GPT-2-medium**: verify actual divisor intervention in the installed transformers version, measure `sigma_wr` over causally valid keys, archive per-layer rows, entropy, KL and perplexity. These are inference perturbation results only, not comparisons of trained models.
3. **Soft-cap provenance**: execute isolated soft-cap and no-softcap gain-32 control arms, fixed identical seeds, record softcap parameter activation and raw outputs. Determine whether historical bridge values were copied or genuinely independent; no correction by picking preferred numbers.
4. **Statistics**: regenerate all matched-pair results directly from released records, with missing-record failures instead of silent fallbacks; publish 4-seed and 8-seed analyses separately and label later seed additions exploratory.
5. **Theory + language**: correct third-order sign, remove deterministic accuracy predictions from KL relationship, fix the inverse-divisor direction (larger divisor flattens attention), fix causal-mask stage attribution, and resolve supplement verification placeholders.
6. **Document edits**: reconcile the complete manuscript and supplement against final empirical outputs; produce tracked-changes DOCX and a point-by-point response letter. Until the experimental gates pass, responses should explicitly say *pending*, never *completed*.

## Verification commands
```bash
python revision/reviewer_round_2026_12/verify_release_evidence.py
python -m pytest tests/
```

Do not overwrite raw records or merge revisions into `main` without verifying claims against archived experiment outputs.

## Resolution (18 December 2026)

- R1.1: 25/25 ZIP artifacts and 75 fresh matched runs; practical equivalence at the stated margin. Historical superiority withdrawn.
- R1.2: positive cubic term verified; fixed-row KL separated from downstream performance.
- R1.3: fresh within-row diagnostic and full matched GPT-2/GPT-2-medium perturbation records archived.
- R1.4: archived four-seed and fresh exploratory eight-seed gains separated, with exact tests and both Holm families. Seven-seed regime and historical independent SST-2 claims withdrawn from inferential use because source records are absent.
- R1.5: historical inactive cap runs withdrawn as active-cap evidence; eight fresh active cap runs archived, capped equivalence not established.
- R1.6 and R2: terminology, causal-stage attribution, and evidence limits corrected in native Word revision proposals supplied separately to the author. These are not public manuscript files and are not a claim of editorial acceptance.
- Read-only verification: original archive SHA-256 preserved, all 25 ZIPs verified, 75 reconstructed records and paired statistics regenerated, gain/cap counts verified.
