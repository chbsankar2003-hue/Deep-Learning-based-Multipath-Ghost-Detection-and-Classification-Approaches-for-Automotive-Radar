# Final results on the Radar Ghost Dataset

Test split (28 recordings, scenarios 11, 14, 17, 18, 19), seeds 42/43/44, mean ± sample standard deviation. One object = one Stage 1 cluster; clusters without a real or ghost label are not scored. Checkpoint and threshold come from the validation split. Generated tables: `docs/results/`.

## Final model (`physics`)

| Metric | Ghost class | Real-object class |
|---|---|---|
| Precision | 0.757 ± 0.013 | 0.923 ± 0.002 |
| Recall | 0.879 ± 0.010 | 0.837 ± 0.016 |
| F1 | 0.813 ± 0.006 | 0.878 ± 0.008 |
| AP | 0.921 ± 0.005 | 0.966 ± 0.001 |

mAP 0.944 ± 0.002, macro F1 0.846 ± 0.006, accuracy 0.853 ± 0.007. End to end on single radar points: precision 0.623 ± 0.019, recall 0.641 ± 0.019, F1 0.632 ± 0.006.

Size: 11,010 + 36,962 = 47,972 parameters. Inference on a laptop CPU: 162 ms per frame on average, of which 153 ms are preprocessing and the Hough reflectors.

## All versions

| Version | Precision | Recall | Ghost F1 | Ghost AP | mAP | Macro F1 | Point F1 |
|---|---|---|---|---|---|---|---|
| First version (isolated-object bug) | 0.897 ± 0.026 | 0.548 ± 0.019 | 0.680 ± 0.013 | 0.722 ± 0.015 | 0.775 ± 0.008 | 0.773 ± 0.007 | 0.528 ± 0.017 |
| No reflection edges | 0.672 ± 0.012 | 0.773 ± 0.006 | 0.719 ± 0.009 | 0.721 ± 0.002 | 0.821 ± 0.002 | 0.768 ± 0.005 | 0.514 ± 0.007 |
| Bug fixed, mirror position only | 0.768 ± 0.020 | 0.826 ± 0.026 | 0.795 ± 0.002 | 0.875 ± 0.014 | 0.914 ± 0.009 | 0.835 ± 0.003 | 0.616 ± 0.005 |
| As published (Eq. 4-8) | 0.606 ± 0.019 | 0.831 ± 0.005 | 0.701 ± 0.014 | 0.734 ± 0.011 | 0.824 ± 0.007 | 0.736 ± 0.012 | 0.470 ± 0.018 |
| As published, edge direction reversed | 0.723 ± 0.007 | 0.850 ± 0.027 | 0.781 ± 0.015 | 0.867 ± 0.013 | 0.907 ± 0.006 | 0.819 ± 0.009 | 0.594 ± 0.012 |
| **Final model `physics`** | 0.757 ± 0.013 | 0.879 ± 0.010 | 0.813 ± 0.006 | 0.921 ± 0.005 | 0.944 ± 0.002 | 0.846 ± 0.006 | 0.632 ± 0.006 |

The first version is evaluated here on rebuilt graphs. Its original archived result is precision 0.8942, recall 0.5377, F1 0.6715 ± 0.0103, AP 0.7115; the seed 42 graphs of that run could not be reproduced exactly.

## Comparison with the publication (percent)

| | AP object | AP ghost | mAP | F1 object | F1 ghost |
|---|---|---|---|---|---|
| PAGNN, Ding et al. 2026, Table 1 | 90.26 | 74.12 | 82.19 | 84.39 | 52.25 |
| Our implementation as published | 91.4 | 73.4 | 82.4 | 77.1 | 70.1 |
| Our final model | 96.6 | 92.1 | 94.4 | 87.8 | 81.3 |
| Basic GNN of the publication | 89.53 | 57.09 | 73.31 | 73.55 | 45.79 |
| Ours without reflection edges | 92.0 | 72.1 | 82.1 | 81.8 | 71.9 |

The AP values of the published architecture are reproduced closely. The numbers are not strictly comparable: the publication holds out 20 % of the training set for validation and does not describe how clusters are matched to labels, and unlabelled clusters are not scored here.

## Points that must be reported

- `physics` was fixed before the test evaluation. On the full validation split `paper_rev` was marginally better (F1 0.957 against 0.952); on held-out training scenarios `physics` was (0.857 against 0.852).
- The version as published was not better than the model without reflection edges in F1 (0.701 against 0.719), so the large benefit of the attention layer in the publication was not reproduced.
- Precision falls with range (F1 0.905 at 10-20 m, 0.619 at 30-40 m): distant real objects in new places are often called ghosts. On validation, which shares its scenarios with the training data, this effect is small.

## Differences between `physics` and the publication

- Each object also receives its own features (self-loop in EdgeConv); the publication does not say whether the graph contains self-loops.
- Every reflection edge carries seven values (consistency, ghost type, residuals, velocity difference) instead of one.
- The attention can choose "no reflection fits". Edges run from the source object to the ghost candidate.
- Simplified occlusion score (occluded or not) instead of Eq. 5; logarithm of the amplitude; checkpoint by ghost AP instead of mAP.
