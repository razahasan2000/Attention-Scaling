# Fresh replacement programme: verified outputs

Run [50359706583](https://github.com/razahasan2000/Attention-Scaling/actions/runs/50359706583): 44/44 jobs, 39 complete training shards, 207 unique records. 42 artifact sizes and GitHub SHA-256 digests verified. Earlier failed attempt remains unchanged.

New experiments are not original historical recovery. The historical 314 Stage-1 and 248 follow-up records remain unavailable. All prior raw archives are unchanged.

All differences are standard minus alternative; classification units pp, LM PPL units. Holm within labelled families; 95% intervals unadjusted; accuracy equivalence margin ±0.5 pp. LM main analysis uses 5% baseline PPL; the originally staged ±1 unit sensitivity is kept separately.

## New matched comparisons

| Phase | Spec/endpoint | Alternative | n | Std | Alt | Difference | CI95 | dz | Holm t p | Holm exact W p | Holm TOST p |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| bridge | qk/test_acc | dk | 4 | 78.20625 | 78.16250 | 0.04375 | [-1.08159, 1.16909] | 0.061862 | 1 | 1 | 0.20731 |
| bridge | qk/test_acc | temp | 4 | 78.20625 | 78.28125 | -0.07500 | [-0.91887, 0.76887] | -0.14142 | 1 | 1 | 0.20731 |
| gain | g1/test_acc | dk | 4 | 78.22500 | 78.23750 | -0.01250 | [-0.15220, 0.12720] | -0.14237 | 1 | 1 | 0.00078223 |
| gain | g1/test_acc | temp | 4 | 78.22500 | 78.23750 | -0.01250 | [-0.11775, 0.09275] | -0.18898 | 1 | 1 | 0.00067729 |
| gain | g16/test_acc | dk | 4 | 78.33750 | 78.21250 | 0.12500 | [-0.54618, 0.79618] | 0.29635 | 1 | 1 | 0.086725 |
| gain | g16/test_acc | temp | 4 | 78.33750 | 78.36250 | -0.02500 | [-0.38523, 0.33523] | -0.11043 | 1 | 1 | 0.024688 |
| gain | g2/test_acc | dk | 4 | 78.23750 | 78.24375 | -0.00625 | [-0.16987, 0.15737] | -0.060783 | 0.99005 | 1 | 0.0011979 |
| gain | g2/test_acc | temp | 4 | 78.23750 | 78.22500 | 0.01250 | [-0.03886, 0.06386] | 0.3873 | 0.99005 | 1 | 7.9678e-05 |
| gain | g4/test_acc | dk | 4 | 78.19375 | 78.20000 | -0.00625 | [-0.24576, 0.23326] | -0.041523 | 1 | 1 | 0.0071902 |
| gain | g4/test_acc | temp | 4 | 78.19375 | 78.23750 | -0.04375 | [-0.26494, 0.17744] | -0.31473 | 1 | 1 | 0.0071902 |
| gain | g8/test_acc | dk | 4 | 78.36250 | 78.23125 | 0.13125 | [-0.21307, 0.47557] | 0.60655 | 0.31189 | 0.5 | 0.028309 |
| gain | g8/test_acc | temp | 4 | 78.36250 | 78.19375 | 0.16875 | [-0.09587, 0.43337] | 1.0147 | 0.27083 | 0.5 | 0.028309 |
| regime | big/test_acc | dk | 7 | 85.63929 | 85.58214 | 0.05714 | [-0.26092, 0.37521] | 0.16616 | 0.78514 | 1 | 0.014372 |
| regime | big/test_acc | temp | 7 | 85.63929 | 85.53214 | 0.10714 | [-0.17751, 0.39180] | 0.34811 | 0.78514 | 1 | 0.014372 |
| regime128 | big_dk128/test_acc | dk | 7 | 85.82143 | 85.56071 | 0.26071 | [-0.03170, 0.55313] | 0.82457 | 0.1438 | 0.3125 | 0.046066 |
| regime128 | big_dk128/test_acc | temp | 7 | 85.82143 | 85.69286 | 0.12857 | [-0.04364, 0.30078] | 0.69048 | 0.1438 | 0.3125 | 0.0018696 |
| sst2ind | /testB_acc | dk | 25 | 67.13761 | 67.17431 | -0.03670 | [-0.17247, 0.09908] | -0.11157 | 0.81821 | 0.97026 | 1.3939e-07 |
| sst2ind | /testB_acc | temp | 25 | 67.13761 | 67.09174 | 0.04587 | [-0.06681, 0.15856] | 0.16803 | 0.81821 | 0.97026 | 1.5733e-08 |
| sst2ind | /test_acc | dk | 25 | 66.26606 | 66.19266 | 0.07339 | [-0.03497, 0.18175] | 0.27959 | 0.17492 | 0.16388 | 1.1968e-08 |
| sst2ind | /test_acc | temp | 25 | 66.26606 | 66.18349 | 0.08257 | [0.01088, 0.15425] | 0.47544 | 0.051522 | 0.089844 | 1.2114e-11 |
| lmgain | s128_g1/ppl | dk | 3 | 2153.88044 | 2153.78795 | 0.09250 | [-2.35729, 2.54228] | 0.093794 | 1 | 1 | 1.3999e-05 |
| lmgain | s128_g1/ppl | temp | 3 | 2153.88044 | 2153.84334 | 0.03710 | [-1.33213, 1.40633] | 0.067312 | 1 | 1 | 8.7376e-06 |
| lmgain | s128_g4/ppl | dk | 3 | 2153.62441 | 2153.85291 | -0.22850 | [-7.03468, 6.57768] | -0.083398 | 1 | 1 | 0.00010832 |
| lmgain | s128_g4/ppl | temp | 3 | 2153.62441 | 2154.23874 | -0.61433 | [-3.93944, 2.71078] | -0.45896 | 1 | 1 | 5.2095e-05 |

## Twelve gain contrasts: common four seeds

| Phase | Spec/endpoint | Alternative | n | Std | Alt | Difference | CI95 | dz | Holm t p | Holm exact W p | Holm TOST p |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| gain | g1/test_acc | dk | 4 | 78.22500 | 78.23750 | -0.01250 | [-0.15220, 0.12720] | -0.14237 | 1 | 1 | 0.0078223 |
| gain | g1/test_acc | temp | 4 | 78.22500 | 78.23750 | -0.01250 | [-0.11775, 0.09275] | -0.18898 | 1 | 1 | 0.0037251 |
| gain | g16/test_acc | dk | 4 | 78.33750 | 78.21250 | 0.12500 | [-0.54618, 0.79618] | 0.29635 | 1 | 1 | 0.26018 |
| gain | g16/test_acc | temp | 4 | 78.33750 | 78.36250 | -0.02500 | [-0.38523, 0.33523] | -0.11043 | 1 | 1 | 0.074064 |
| gain | g2/test_acc | dk | 4 | 78.23750 | 78.24375 | -0.00625 | [-0.16987, 0.15737] | -0.060783 | 1 | 1 | 0.010781 |
| gain | g2/test_acc | temp | 4 | 78.23750 | 78.22500 | 0.01250 | [-0.03886, 0.06386] | 0.3873 | 1 | 1 | 0.00047807 |
| gain | g4/test_acc | dk | 4 | 78.19375 | 78.20000 | -0.00625 | [-0.24576, 0.23326] | -0.041523 | 1 | 1 | 0.028761 |
| gain | g4/test_acc | temp | 4 | 78.19375 | 78.23750 | -0.04375 | [-0.26494, 0.17744] | -0.31473 | 1 | 1 | 0.028761 |
| gain | g8/test_acc | dk | 4 | 78.36250 | 78.23125 | 0.13125 | [-0.21307, 0.47557] | 0.60655 | 1 | 1 | 0.084409 |
| gain | g8/test_acc | temp | 4 | 78.36250 | 78.19375 | 0.16875 | [-0.09587, 0.43337] | 1.0147 | 1 | 1 | 0.074064 |
| gain | g32/test_acc | dk | 4 | 76.81250 | 78.21250 | -1.40000 | [-2.66675, -0.13325] | -1.7586 | 0.42895 | 1 | 1 |
| gain | g32/test_acc | temp | 4 | 76.81250 | 78.33750 | -1.52500 | [-2.13956, -0.91044] | -3.9485 | 0.050786 | 1 | 1 |

## Twelve gain contrasts: exploratory eight-seed gain-32

| Phase | Spec/endpoint | Alternative | n | Std | Alt | Difference | CI95 | dz | Holm t p | Holm exact W p | Holm TOST p |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| gain | g1/test_acc | dk | 4 | 78.22500 | 78.23750 | -0.01250 | [-0.15220, 0.12720] | -0.14237 | 1 | 1 | 0.0078223 |
| gain | g1/test_acc | temp | 4 | 78.22500 | 78.23750 | -0.01250 | [-0.11775, 0.09275] | -0.18898 | 1 | 1 | 0.0037251 |
| gain | g16/test_acc | dk | 4 | 78.33750 | 78.21250 | 0.12500 | [-0.54618, 0.79618] | 0.29635 | 1 | 1 | 0.26018 |
| gain | g16/test_acc | temp | 4 | 78.33750 | 78.36250 | -0.02500 | [-0.38523, 0.33523] | -0.11043 | 1 | 1 | 0.074064 |
| gain | g2/test_acc | dk | 4 | 78.23750 | 78.24375 | -0.00625 | [-0.16987, 0.15737] | -0.060783 | 1 | 1 | 0.010781 |
| gain | g2/test_acc | temp | 4 | 78.23750 | 78.22500 | 0.01250 | [-0.03886, 0.06386] | 0.3873 | 1 | 1 | 0.00047807 |
| gain | g4/test_acc | dk | 4 | 78.19375 | 78.20000 | -0.00625 | [-0.24576, 0.23326] | -0.041523 | 1 | 1 | 0.028761 |
| gain | g4/test_acc | temp | 4 | 78.19375 | 78.23750 | -0.04375 | [-0.26494, 0.17744] | -0.31473 | 1 | 1 | 0.028761 |
| gain | g8/test_acc | dk | 4 | 78.36250 | 78.23125 | 0.13125 | [-0.21307, 0.47557] | 0.60655 | 1 | 1 | 0.084409 |
| gain | g8/test_acc | temp | 4 | 78.36250 | 78.19375 | 0.16875 | [-0.09587, 0.43337] | 1.0147 | 1 | 1 | 0.074064 |
| gain | g32/test_acc | dk | 8 | 76.88125 | 78.57812 | -1.69687 | [-2.38341, -1.01034] | -2.0663 | 0.0069754 | 0.09375 | 1 |
| gain | g32/test_acc | temp | 8 | 76.88125 | 78.68437 | -1.80312 | [-2.36787, -1.23838] | -2.6692 | 0.0015803 | 0.09375 | 1 |

## Strict ±1 PPL sensitivity

| Phase | Spec/endpoint | Alternative | n | Std | Alt | Difference | CI95 | dz | Holm t p | Holm exact W p | Holm TOST p |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| lmgain | s128_g1/ppl | dk | 3 | 2153.88044 | 2153.78795 | 0.09250 | [-2.35729, 2.54228] | 0.093794 | 1 | 1 | 0.126 |
| lmgain | s128_g1/ppl | temp | 3 | 2153.88044 | 2153.84334 | 0.03710 | [-1.33213, 1.40633] | 0.067312 | 1 | 1 | 0.094066 |
| lmgain | s128_g4/ppl | dk | 3 | 2153.62441 | 2153.85291 | -0.22850 | [-7.03468, 6.57768] | -0.083398 | 1 | 1 | 0.66723 |
| lmgain | s128_g4/ppl | temp | 3 | 2153.62441 | 2154.23874 | -0.61433 | [-3.93944, 2.71078] | -0.45896 | 1 | 1 | 0.66723 |

## Interpretation

Fresh SST-2 evalA and evalB contrasts are non-significant after Holm and equivalent within ±0.5 pp. Fresh 7-seed regime comparisons show no Holm-significant superiority, including head dimension 128; all four final-epoch contrasts pass the specified margin. The regime split was reconstructed (6,000/500/4,000) using a training-only vocabulary, not recovered. Head count and head dimension vary together. QK-Norm comparisons are non-significant but do not establish equivalence. LM gain comparisons are non-significant, and pass the manuscript 5% margin; none pass the stricter ±1 PPL sensitivity. The realized LM vocabulary is 5,938 vs the historical 5,655, making this a distinct reconstruction. The new AG News replica data have the original frozen processed SHA-256; gain-32 records are from the earlier fresh audit, not rerun or double counted.
