# Follow-up replacement programme — proposed, not yet executed

Original Stage-1 per-seed logs/checkpoints (314 records) and follow-up raw file (248 records) remain unavailable. The author confirmed the missing folder is unavailable. GitHub history for both raw file paths is empty; no historical workflow artifacts or releases contain them. This programme does not recover history and cannot restore the 91.23% claim.

## Fresh schedule

| Phase | Runs | Seeds |
|---|---:|---|
| Independent SST-2 evalA/evalB | 75 | 1001–1025 |
| AG News regime d_k=32 | 21 | 1001–1007 |
| AG News regime d_k=128 | 21 | 1001–1007 |
| AG News gain 1,2,4,8,16 | 60 | 1001–1004 |
| QK-normalisation bridge | 12 | 1001–1004 |
| WikiText-2 gain 1,4 | 18 | 1001–1003 |

Full: 207 new training runs covering the outstanding follow-up configurations. Targeted: first three rows (117). The 75 fresh Stage-1, 24 gain-32 and 8 cap-3 runs verified in PR #1 already cover original follow-up configuration families; do not relaunch or double-count them. The original 314 historical Stage-1 runs are not recoverable or claimed replicated in full; existing fresh Stage-1 AG News is the replacement for its central inference.

The exact historical big AG News split is missing. Freeze a new RNG42 split of 6,000 train, 500 validation and 4,000 official test, train-only 12,000-cap vocabulary, 64 tokens, 8 epochs, 32 batch size. The matched seeds, two head configurations, probe schedule and architecture are restored from the documented runner. The SST-2 parquet snapshot is checksum-pinned; use 2,000 train, 500 disjoint validation, 436 evalA and 436 evalB from official GLUE dev. Preserve realized vocabulary and use at least the historical 1870 embedding size; if the realized vocabulary exceeds that, record the necessary increase. No official unlabeled test is used. The original replica gain preprocessing is reused; WikiText-2 raw source files are checksum-pinned. Prep artifacts retain split indices, processed arrays, checksums and vocabularies where generated.

Each shard contains exactly one dataset and seed group, with raw JSONL, code/data hashes, actual initial-state hashes and order hashes. Require all three variants in each arm, identical initial state, and exact phase/seed/variant keys. Never alter results/results.jsonl or previously archived outputs. Failed or incomplete files remain separate; aggregation fails closed.

Aggregate using `python revision/reviewer_round_2026_12/replacement/aggregate.py <extracted-shard-directory> <new-output.json> --scope full` (or targeted). The code computes paired t, exact signed-rank with integer correctness contrasts, paired effect sizes, 95%/90% CI, Holm and TOST (0.5 percentage point accuracy; 1 perplexity unit as documented replica margin), and flags zero-variance parametric tests as undefined. It separately reports the fresh ten-comparison gain family; do not combine with old gains without validating raw provenance. The longer-regime trajectories are exploratory; no post hoc change to the 7-seed sample or choice of endpoints.

Do not describe these runs as recovered historical data or claim reviewer acceptance. Only after artifact validation should results, figures, manuscript and response be revised.

## Execution attempt 1 — 18 December 2026

Run 50358683834: all 3 data preparations passed; all 39 training shards failed before training at instrumentation because QK normalization is a Block property, not an Attention property. No experiment completion is credited. Failure artifacts/logs are retained separately. The retry fixes this instrumentation, asserts actual layer normalization modules, and gates the full matrix on a real-Torch smoke test of six model families. No scientific configuration, seed, input data or statistical endpoint was changed.
