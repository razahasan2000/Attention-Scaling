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

## Stage-1 progress

Completed fresh training records across all phases: 44. Only complete 25-seed shards may support a final Stage-1 conclusion.
