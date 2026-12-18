# Verified reviewer tables

Differences in percentage points (standard minus alternative except where specified). 95% paired t CI, Holm within the two-comparison family. The fresh eight-seed extension is exploratory.

| Analysis set | Contrast | n | Mean difference | 95% CI | Paired dz | Holm t p | Exact Wilcoxon p | TOST p |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Archived | standard − dk | 4 | -1.400 | [-2.667, -0.133] | -1.759 | 0.038995 | 0.125000 | 0.945591 |
| Archived | standard − temp | 4 | -1.525 | [-2.140, -0.910] | -3.949 | 0.008464 | 0.125000 | 0.993472 |
| Fresh | standard − dk | 8 | -1.697 | [-2.383, -1.010] | -2.066 | 0.000634 | 0.007812 | 0.997777 |
| Fresh | standard − temp | 8 | -1.803 | [-2.368, -1.238] | -2.669 | 0.000263 | 0.007812 | 0.999525 |

## Fresh active-cap arms (n=4, verified cap=3)

| Comparison | Difference (pp) | 95% CI | p paired t | p exact Wilcoxon | TOST p |
|---|---:|---|---:|---:|---:|
| cap3 minus uncapped (standard) | +1.381 | [+0.736, +2.026] | 0.006463 | 0.125000 | 0.988767 |
| cap3 minus uncapped (dk) | +0.000 | [-0.032, +0.032] | 1.000000 | 1.000000 | 0.000009 |
| cap3 standard minus dk | -0.019 | [-0.678, +0.641] | 0.933618 | 1.000000 | 0.051449 |

The historical cap-labelled results are withdrawn as active-cap observations. A non-significant test is not evidence of equivalence.

## GPT-2 inference PPL: complete matched samples only

| Model | Run ID | Predicted tokens | Standard | Reciprocal | Temperature |
|---|---|---:|---:|---:|---:|
| gpt2 | gpt2_batches | 20320 | 49.302 | 5374.067 | 83.341 |
| gpt2-medium | gpt2-medium_batches | 20320 | 36.145 | 1517.580 | 47.720 |
| gpt2-medium | gpt2-medium_pilot_batches | 1016 | 29.425 | 1421.784 | 39.462 |

Incomplete prefixes are excluded from this table. The eight-sequence pilot is distinct from the 160-sequence full runs.

## Stage-1 completed reconstruction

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

The 12 local Stage-1 observations overlap the 75 remote reconstruction records; do not count them as independent seeds.
