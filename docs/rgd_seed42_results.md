# Corrected PAGNN RGD Results — Seed 42

## Experiment configuration

- Dataset: Radar Ghost Dataset
- Split: sequence-disjoint train / validation / test
- Stage 1: full training split, 20 epochs
- Stage 2: full cached training split, 20 epochs
- Optimizer: Adam
- Learning rate: 0.001
- Random seed: 42
- Evaluation unit: object clusters
- Threshold selection: maximum ghost F1 on validation predictions
- Selected threshold: 0.6015975

## Validation results

- Objects: 3,941
- Ghost precision: 0.91847
- Ghost recall: 0.59019
- Ghost F1: 0.71861
- Macro F1: 0.79483
- Accuracy: 0.82314
- Ghost AP: 0.76721

## Test results

- Objects: 13,445
- Ghost precision: 0.89132
- Ghost recall: 0.53333
- Ghost F1: 0.66735
- Macro F1: 0.76552
- Accuracy: 0.80662
- Ghost AP: 0.70706

## Test ghost F1 by range

| Range | Objects | Ghost F1 |
|---|---:|---:|
| 0–10 m | 2,317 | 0.84884 |
| 10–20 m | 5,264 | 0.74702 |
| 20–30 m | 4,576 | 0.59597 |
| 30–40 m | 1,240 | 0.53268 |
| 40–50 m | 48 | 0.18182 |

There were no evaluated objects beyond 50 m.

## Important limitations

1. These are seed-42 results, not the required three-seed mean and standard deviation.
2. Metrics are object-cluster-level binary real/ghost metrics.
3. They are not directly comparable to the published PAGNN benchmark until the dataset split, object matching, metric definitions and evaluation protocol are aligned.
4. The current implementation contains approximations, including the occlusion feature.
5. The reported graph-forward timing is not complete end-to-end frame latency.
6. Reflection-type analysis and the full three-seed experiment remain outstanding.

Do not interpret this document as claiming completion of those outstanding experiments.
