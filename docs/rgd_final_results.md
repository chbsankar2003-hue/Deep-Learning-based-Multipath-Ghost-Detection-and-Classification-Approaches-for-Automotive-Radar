# Radar Ghost Dataset — Final Results

## Experiment configuration

- Model: paper-aligned PAGNN implementation.
- Dataset: Radar Ghost Dataset.
- Seed: 42.
- Stage 1: 20-epoch full training run.
- Stage 2: trained on cached object graphs.
- Threshold: selected using validation ghost F1 only.
- Evaluation unit: object clusters.

## Dataset and training

- Stage 1 training frames per epoch: 29,907
- Stage 1 validation frames: 3,793
- Stage 1 total training time: 36.24 hours
- Best Stage 1 validation-loss epoch: 15
- Stage 2 parameters: 36,322

## Validation results

- Objects: 3,941
- Ghost precision: 0.9002
- Ghost recall: 0.6041
- Ghost F1: 0.7230
- Macro F1: 0.7964
- Ghost AP: 0.7688

## Held-out test results

- Objects: 13,445
- Ghost precision: 0.8697
- Ghost recall: 0.5391
- Ghost F1: 0.6656
- Macro F1: 0.7630
- Accuracy: 0.8030
- Ghost AP: 0.7039
- Frozen threshold: 0.641591

## Test performance by range

| Range | Objects | Ghost precision | Ghost recall | Ghost F1 | Ghost AP |
|---|---:|---:|---:|---:|---:|
| 0-10m | 2317 | 0.9036 | 0.8065 | 0.8523 | 0.8231 |
| 10-20m | 5264 | 0.9546 | 0.6120 | 0.7458 | 0.8121 |
| 20-30m | 4576 | 0.7871 | 0.4793 | 0.5958 | 0.6902 |
| 30-40m | 1240 | 0.7725 | 0.3937 | 0.5216 | 0.5424 |
| 40-50m | 48 | 1.0000 | 0.1000 | 0.1818 | 0.2915 |
| 50-infm | 0 | — | — | — | — |

## Annotation category audit

The accompanying JSON contains the observed human-readable labels, raw label IDs, encoded bounce fields, sensors, and mirror metadata from the test split. These are annotation distributions, not category-wise model scores. Physical meanings must be confirmed against the dataset annotation specification before reporting reflection-type performance.

## Limitations and interpretation

- This is a single-seed result.
- This is an object-cluster-level binary real/ghost evaluation.
- The metrics must not be presented as a directly comparable reproduction of the published PAGNN results without protocol alignment.
- Stage 2 timing is graph-forward timing, not complete radar-frame latency.
- The current occlusion feature is approximate.
- Standard VoD labels are not a substitute for verified multipath labels.

## Reproducibility

The model checkpoints, cached graphs, validation/test predictions, and detailed JSON results are retained under `outputs/pagnn_paper_corrected/`.
