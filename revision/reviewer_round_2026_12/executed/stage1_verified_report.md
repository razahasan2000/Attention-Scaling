# Stage-1 fresh AG News reconstruction — 18 December 2026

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
