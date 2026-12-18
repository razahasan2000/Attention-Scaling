# December reviewer round: executed evidence and remaining gates

Snapshot: 18 December 2026. **Verified code/evidence release; separate author approval needed for journal submission.** Original historical raw records are preserved.

## Completed locally (real CPU compute)

- Recomputed 40 matched-seed comparisons from all 467 archived records. The source Git blob is c63f58faad0c2f7919022b31e7af57c818563812; SHA-256 is 614c170d43df79829a15ed3b8590ecaf081f9fac889a82b415d5410b045c03b1.
- Ran 184,320 fixed-logit numerical evaluations over Gaussian, skewed lognormal and t3 rows. The Taylor cubic term is +delta^3 kappa3(beta1)/6 using the *tilted* third cumulant. The uniform within-row variance is a near-uniform approximation, not an accuracy prediction.
- Ran 24 fresh uncapped AG News gain-32 jobs (8 seeds x 3 divisors) and 8 fresh cap-3 jobs (4 seeds x 2 divisors). All historical 4-seed uncapped outcomes reproduced. The historical cap-labelled rows had cap=0; corrected runs have cap=3.0, separately recorded. Matched initial states and active-cap forward output were independently checked in Torch CPU.
- Gain 32 fresh eight-seed standard minus reciprocal: -1.696875 pp, dz=-2.06634, 95% CI [-2.38341,-1.01034], Holm paired-t p=0.00063413, exact Wilcoxon p=0.0078125, TOST p=0.997777. Standard minus temperature: -1.803125 pp, dz=-2.66924, CI [-2.36787,-1.23838], Holm p=0.000263382, exact Wilcoxon p=0.0078125, TOST p=0.999525. These are exploratory fresh reruns, not recovery of the missing historical raw file. The manuscript's 76.88/78.58 values are exactly the eight-seed uncapped means.
- Active cap standard 78.19375%, reciprocal 78.21250%; uncapped standard 76.81250%, reciprocal 78.21250% (four matched seeds). Cap improves standard by +1.38125 pp, 95% CI [0.73622,2.02628], Holm t p=0.012926; exact Wilcoxon p=0.125. Capped standard minus reciprocal -0.01875 pp, CI [-0.67834,0.64084], TOST p=0.05145 at ±0.5 pp: equivalence not established.
- GPT-2 and GPT-2-medium corrected eight-sequence baseline diagnostics: layer mean sigma_wr 24.5255 and 18.8256 respectively, versus pooled-valid SD 40.7906 and 28.1986. Mean baseline same-row KL(std||dk) 1.44379 / 1.53919 nats. Actual attention intervention via Q projection scaling changed model output logits. GPT-2 full 160-sequence perturbation PPL 49.3021 / 5374.0669 / 83.3406; GPT-2-medium full 160-sequence perturbation PPL 36.145 / 1517.580 / 47.720; the separate eight-sequence pilot is 29.4254 / 1421.7840 / 39.4619. Both full runs have 20,320 predicted tokens per divisor. Do not mix these samples.
- The corrected model constructor and numerical tests are in this branch; raw JSONL, configs, data/model hashes, aggregate outputs and regenerated SVG figures are separate from historical files.

## Completed remote Stage-1 reconstruction

GitHub Actions run [50290509632](https://github.com/razahasan2000/Attention-Scaling/actions/runs/50290509632): 25/25 successful jobs, 25 validated archives, 75 fresh runs. This reconstruction is not recovery of the original historical records.

| Variant | n | Mean accuracy (%) | Sample SD (pp) |
|---|---:|---:|---:|
| standard | 25 | 87.660526 | 0.293335 |
| dk | 25 | 87.641053 | 0.284586 |
| temp | 25 | 87.640526 | 0.289766 |

Standard minus alternative. Holm adjustment within each family of two contrasts; equivalence margin ±0.5 pp. Wilcoxon exact sign permutations use integer test-correct count contrasts to handle tied ranks.

| Alternative | Mean difference (pp) | 95% CI | dz | Holm t p | Holm exact Wilcoxon p | Holm TOST p |
|---|---:|---|---:|---:|---:|---:|
| dk | 0.019474 | [-0.000612, 0.039560] | 0.400195 | 0.0587224 | 0.1677 | 5.96308e-26 |
| temp | 0.020000 | [0.002184, 0.037816] | 0.463380 | 0.0587224 | 0.0759268 | 7.05102e-27 |

Neither alternative differs significantly after Holm correction in the paired t or signed-rank tests. Both are equivalent within the specified margin in the new reconstruction. The historical 91.23% standard accuracy and +0.31 pp contrast are not reproduced; remove them from central empirical claims. Historical records remain missing.

## Limitations and publication gates

- Stage-1 original per-seed records/checkpoints and the pre-existing 248 follow-up raw records remain unavailable. A fresh 25-seed reconstruction (75 runs) uses the documented data scale and realised vocabulary 15,471; it is explicitly not exact historical checkpoint recovery.
- Both full-size GPT-2 perplexity passes and both eight-sequence within-row diagnostics are complete.
- The authors supplied native manuscript and supplement DOCX files; full manuscript/supplement tracked revision proposals and a point-by-point response have been prepared separately from the public code repository. Author/editorial approval remains necessary before journal resubmission.
- Other follow-up claims lacking source records (including extended seven-seed regime results and independent SST-2) cannot be certified by this audit alone. Avoid claiming that every historical follow-up run was recovered.

## Reproduce and finish
Run execute_audit.py, test_softcap.py, run_fresh.py, probe_gpt2.py, aggregate_training.py, and aggregate_fresh.py from this folder (paths resolve relative to repository). The remote Stage-1 matrix writes each seed to a separate Action artifact with three records, hashes and split indices. Download all artifacts, then execute aggregate_stage1_shards.py with the extracted artifact directory and a new output JSON path. No job writes to the source results/results.jsonl.

### Full gain-sweep multiplicity reconciliation
The manuscript describes a twelve-comparison gain-sweep family. Recomputed original four-seed gain-32 Holm p-values across that family are 0.428946 (reciprocal) and 0.050786 (temperature), neither significant at 0.05. Exploratory sensitivity replacing only gain-32 estimates with the newly executed eight-seed values (other gain contrasts archived at n=4) gives 0.006975 and 0.001580, which round to the manuscript's 0.007 and 0.002. The two-comparison Holm estimates in earlier audit tables are labelled separately, not substituted for the manuscript family. See executed/gain_sweep_holm12.csv.

### Additional verified checks
The broad repository test suite initially had 52 passes and one failure in inter-head cosine similarity (flat vs unflattened broadcasting). Replacing the inconsistent normalization with flattened L2 normalization resolves the defect; a fresh complete run has **53 passed**, with one unrelated pytest plugin deprecation warning. New mask and seven row-invariance checks also pass. The initial failure log and after-fix log are both retained.

### Release verification

Run `python revision/reviewer_round_2026_12/verify_release_evidence.py` from repository root. It passed against all 25 ZIP checksums, 75 raw records and recomputed paired statistics; the original 467-record file is unchanged. The 12 overlapping local Stage-1 records are not counted as independent. See executed/release_evidence_check.log. The archived 53-test suite pass is retained; the release verification does not rerun training.

## December 2026 follow-up replacement verification

[Workflow 50359706583](https://github.com/razahasan2000/Attention-Scaling/actions/runs/50359706583) completed 44 jobs. All 42 original artifact sizes and SHA-256 digests were independently checked; 39 training ZIPs contain 207 unique fresh records with matched initialization and verified frozen-data manifests. See the [verified replacement evidence](replacement/verified/reviewer_tables.md) and its raw artifacts, comparison CSVs and figures. Processed dataset snapshots are retained privately; split indices and manifests are included here. Together with the earlier 75 Stage-1 reconstructed runs and 32 fresh gain/cap runs, this is 314 distinct fresh training runs; the original 467 archived historical records are unchanged. The historical 314 Stage-1 and 248 follow-up records remain unavailable. These are fresh replacements, not historical recovery.

SST-2 and both reconstructed seven-seed regime endpoints meet the ±0.5 pp equivalence margin; the regime-128 superiority claim is not supported. Fresh QK-Norm is inconclusive at that margin. LM gain contrasts meet the manuscript 5% PPL margin but not the stricter ±1 PPL sensitivity. Gain-32 exploratory eight-seed t contrasts favour alternatives across the 12-comparison family, but exact signed-rank Holm results are nonsignificant. No universal scaling recommendation is warranted.
