# December reviewer round: executed evidence and remaining gates

Snapshot: 18 December 2026. **Not submission-ready.** All updates are on the reviewer audit branch; historical raw records and main are preserved.

## Completed locally (real CPU compute)

- Recomputed 40 matched-seed comparisons from all 467 archived records. The source Git blob is c63f58faad0c2f7919022b31e7af57c818563812; SHA-256 is 614c170d43df79829a15ed3b8590ecaf081f9fac889a82b415d5410b045c03b1.
- Ran 184,320 fixed-logit numerical evaluations over Gaussian, skewed lognormal and t3 rows. The Taylor cubic term is +delta^3 kappa3(beta1)/6 using the *tilted* third cumulant. The uniform within-row variance is a near-uniform approximation, not an accuracy prediction.
- Ran 24 fresh uncapped AG News gain-32 jobs (8 seeds x 3 divisors) and 8 fresh cap-3 jobs (4 seeds x 2 divisors). All historical 4-seed uncapped outcomes reproduced. The historical cap-labelled rows had cap=0; corrected runs have cap=3.0, separately recorded. Matched initial states and active-cap forward output were independently checked in Torch CPU.
- Gain 32 fresh eight-seed standard minus reciprocal: -1.696875 pp, dz=-2.06634, 95% CI [-2.38341,-1.01034], Holm paired-t p=0.00063413, exact Wilcoxon p=0.0078125, TOST p=0.997777. Standard minus temperature: -1.803125 pp, dz=-2.66924, CI [-2.36787,-1.23838], Holm p=0.000263382, exact Wilcoxon p=0.0078125, TOST p=0.999525. These are exploratory fresh reruns, not recovery of the missing historical raw file. The manuscript's 76.88/78.58 values are exactly the eight-seed uncapped means.
- Active cap standard 78.19375%, reciprocal 78.21250%; uncapped standard 76.81250%, reciprocal 78.21250% (four matched seeds). Cap improves standard by +1.38125 pp, 95% CI [0.73622,2.02628], Holm t p=0.012926; exact Wilcoxon p=0.125. Capped standard minus reciprocal -0.01875 pp, CI [-0.67834,0.64084], TOST p=0.05145 at ±0.5 pp: equivalence not established.
- GPT-2 and GPT-2-medium corrected eight-sequence baseline diagnostics: layer mean sigma_wr 24.5255 and 18.8256 respectively, versus pooled-valid SD 40.7906 and 28.1986. Mean baseline same-row KL(std||dk) 1.44379 / 1.53919 nats. Actual attention intervention via Q projection scaling changed model output logits. GPT-2 full 160-sequence perturbation PPL 49.3021 / 5374.0669 / 83.3406; GPT-2-medium full 160-sequence perturbation PPL 36.145 / 1517.580 / 47.720; the separate eight-sequence pilot is 29.4254 / 1421.7840 / 39.4619. Both full runs have 20,320 predicted tokens per divisor. Do not mix these samples.
- The corrected model constructor and numerical tests are in this branch; raw JSONL, configs, data/model hashes, aggregate outputs and regenerated SVG figures are separate from historical files.

## Outstanding

- Stage-1 original per-seed records/checkpoints and the pre-existing 248 follow-up raw records remain unavailable. A fresh 25-seed reconstruction (75 runs) uses the documented data scale and realised vocabulary 15,471; it is explicitly not exact historical checkpoint recovery.
- GitHub Actions [run 50290509632](https://github.com/razahasan2000/Attention-Scaling/actions/runs/50290509632) was observed running; six complete seed ZIPs were downloaded and verified (18 records). The local reconstruction completed four triplets, then the duplicate local queue was intentionally stopped while the independent remote matrix continues. Do not interpret or assert a 25-seed result until all 25 complete raw shards pass aggregate_stage1_shards.py.
- Both full-size GPT-2 perplexity passes and both eight-sequence within-row diagnostics are complete.
- Original editable manuscript DOCX matching the supplied PDF was unavailable. Section-specific tracked Word correction proposals are not a complete manuscript. The supplement tracked edits and point-by-point response are working drafts pending final cross-check and author review.
- Other follow-up claims lacking source records (including extended seven-seed regime results and independent SST-2) cannot be certified by this audit alone. Avoid claiming that every historical follow-up run was recovered.

## Reproduce and finish
Run execute_audit.py, test_softcap.py, run_fresh.py, probe_gpt2.py, aggregate_training.py, and aggregate_fresh.py from this folder (paths resolve relative to repository). The remote Stage-1 matrix writes each seed to a separate Action artifact with three records, hashes and split indices. Download all artifacts, then execute aggregate_stage1_shards.py with the extracted artifact directory and a new output JSON path. No job writes to the source results/results.jsonl.

### Local Stage-1 reconstruction progress
The first two local matched triplets completed: standard seed 1001 87.7105%, seed 1002 87.2368%; reciprocal/temperature 87.7237%, 87.2763%. This is a 2-of-25-seed interim record, not a final Stage-1 estimate. Remote job steps confirmed CPU dependency setup and data retrieval succeeded and the training steps were in progress.

### Full gain-sweep multiplicity reconciliation
The manuscript describes a twelve-comparison gain-sweep family. Recomputed original four-seed gain-32 Holm p-values across that family are 0.428946 (reciprocal) and 0.050786 (temperature), neither significant at 0.05. Exploratory sensitivity replacing only gain-32 estimates with the newly executed eight-seed values (other gain contrasts archived at n=4) gives 0.006975 and 0.001580, which round to the manuscript's 0.007 and 0.002. The two-comparison Holm estimates in earlier audit tables are labelled separately, not substituted for the manuscript family. See executed/gain_sweep_holm12.csv.

### Additional verified checks
The broad repository test suite initially had 52 passes and one failure in inter-head cosine similarity (flat vs unflattened broadcasting). Replacing the inconsistent normalization with flattened L2 normalization resolves the defect; a fresh complete run has **53 passed**, with one unrelated pytest plugin deprecation warning. New mask and seven row-invariance checks also pass. The initial failure log and after-fix log are both retained.
The original three reconstruction seeds (1001–1003) reproduce means 87.592105% standard, 87.583333% dk, 87.592105% temperature (the historical three-seed scale reconstruction, not the original 25-seed Stage-1 claim). Four complete local triplets (12 runs) are available. Six remote shards (18 records) were downloaded and validated; the nine records overlapping local runs matched exactly. The remote workflow continues and is not marked complete.
