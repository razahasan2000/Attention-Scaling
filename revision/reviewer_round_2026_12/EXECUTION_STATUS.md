# December reviewer round: executed evidence and remaining gates

Snapshot: 18 December 2026. **Not submission-ready.** All updates are on the reviewer audit branch; historical raw records and main are preserved.

## Completed locally (real CPU compute)

- Recomputed 40 matched-seed comparisons from all 467 archived records. The source Git blob is c63f58faad0c2f7919022b31e7af57c818563812; SHA-256 is 614c170d43df79829a15ed3b8590ecaf081f9fac889a82b415d5410b045c03b1.
- Ran 184,320 fixed-logit numerical evaluations over Gaussian, skewed lognormal and t3 rows. The Taylor cubic term is +delta^3 kappa3(beta1)/6 using the *tilted* third cumulant. The uniform within-row variance is a near-uniform approximation, not an accuracy prediction.
- Ran 24 fresh uncapped AG News gain-32 jobs (8 seeds x 3 divisors) and 8 fresh cap-3 jobs (4 seeds x 2 divisors). All historical 4-seed uncapped outcomes reproduced. The historical cap-labelled rows had cap=0; corrected runs have cap=3.0, separately recorded. Matched initial states and active-cap forward output were independently checked in Torch CPU.
- Gain 32 fresh eight-seed standard minus reciprocal: -1.696875 pp, dz=-2.06634, 95% CI [-2.38341,-1.01034], Holm paired-t p=0.00063413, exact Wilcoxon p=0.0078125, TOST p=0.997777. Standard minus temperature: -1.803125 pp, dz=-2.66924, CI [-2.36787,-1.23838], Holm p=0.000263382, exact Wilcoxon p=0.0078125, TOST p=0.999525. These are exploratory fresh reruns, not recovery of the missing historical raw file. The manuscript's 76.88/78.58 values are exactly the eight-seed uncapped means.
- Active cap standard 78.19375%, reciprocal 78.21250%; uncapped standard 76.81250%, reciprocal 78.21250% (four matched seeds). Cap improves standard by +1.38125 pp, 95% CI [0.73622,2.02628], Holm t p=0.012926; exact Wilcoxon p=0.125. Capped standard minus reciprocal -0.01875 pp, CI [-0.67834,0.64084], TOST p=0.05145 at ±0.5 pp: equivalence not established.
- GPT-2 and GPT-2-medium corrected eight-sequence baseline diagnostics: layer mean sigma_wr 24.5255 and 18.8256 respectively, versus pooled-valid SD 40.7906 and 28.1986. Mean baseline same-row KL(std||dk) 1.44379 / 1.53919 nats. Actual attention intervention via Q projection scaling changed model output logits. GPT-2 full 160-sequence perturbation PPL 49.3021 / 5374.0669 / 83.3406; GPT-2-medium 8-sequence pilot 29.4254 / 1421.7840 / 39.4619. Do not compare complete and partial PPL prefixes. The separate full-medium run is incomplete at this snapshot.
- The corrected model constructor and numerical tests are in this branch; raw JSONL, configs, data/model hashes, aggregate outputs and regenerated SVG figures are separate from historical files.

## Outstanding

- Stage-1 original per-seed records/checkpoints and the pre-existing 248 follow-up raw records remain unavailable. A fresh 25-seed reconstruction (75 runs) uses the documented data scale and realised vocabulary 15,471; it is explicitly not exact historical checkpoint recovery.
- GitHub Actions [run 50290509632](https://github.com/razahasan2000/Attention-Scaling/actions/runs/50290509632) was observed running, six seeds in progress and nineteen queued; no artifacts yet. The local reconstruction also began. Do not interpret or assert a 25-seed result until all 25 complete raw shards pass aggregate_stage1_shards.py.
- Fresh full-size GPT-2-medium perplexity pass is not complete. Corrected eight-sequence diagnostic is complete.
- Original editable manuscript DOCX matching the supplied PDF was unavailable. Section-specific tracked Word correction proposals are not a complete manuscript. The supplement tracked edits and point-by-point response are working drafts pending final cross-check and author review.
- Other follow-up claims lacking source records (including extended seven-seed regime results and independent SST-2) cannot be certified by this audit alone. Avoid claiming that every historical follow-up run was recovered.

## Reproduce and finish
Run execute_audit.py, test_softcap.py, run_fresh.py, probe_gpt2.py, aggregate_training.py, and aggregate_fresh.py from this folder (paths resolve relative to repository). The remote Stage-1 matrix writes each seed to a separate Action artifact with three records, hashes and split indices. Download all artifacts, then execute aggregate_stage1_shards.py with the extracted artifact directory and a new output JSON path. No job writes to the source results/results.jsonl.
