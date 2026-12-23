# Radar Ghost Dataset — Three-Seed Final Results

## Experiment configuration

- Model: paper-aligned PAGNN implementation.
- Dataset: Radar Ghost Dataset (RGD).
- Random seeds: 42, 43, 44.
- Stage 1: 20 epochs; Adam optimizer; learning rate 1e-3.
- Stage 1 checkpoint selection: minimum validation loss.
- Stage 2: 20 epochs; Adam optimizer; learning rate 1e-3.
- Stage 2 checkpoint selection: highest validation ghost average precision (AP).
- Stage 1 is frozen during Stage 2 training.
- Evaluation unit: object clusters; binary real-object versus ghost classification.
- Each seed's decision threshold is selected by validation ghost F1 and frozen before test evaluation.

## Dataset and training

| Split | Frames |
|---|---:|
| Train | 29,907 |
| Validation | 3,793 |
| Test | 9,093 |

The Stage 1 training script selects its checkpoint using validation loss. For seed 42, the recorded best validation-loss epoch was 15. Stage 2 uses validation ghost AP for checkpoint selection. This distinction is retained here for methodological transparency.

## Three-seed held-out test results

| Metric | Mean ± sample standard deviation |
|---|---:|
| Ghost precision | 0.8942 ± 0.0292 |
| Ghost recall | 0.5377 ± 0.0044 |
| Ghost F1 | 0.6715 ± 0.0103 |
| Macro F1 | 0.7685 ± 0.0073 |
| Accuracy | 0.8092 ± 0.0065 |
| Ghost AP | 0.7115 ± 0.0122 |

The standard deviations are across the three independent seeds; they are not confidence intervals.

## Per-seed test results

| Seed | Test objects | Frozen threshold | Ghost precision | Ghost recall | Ghost F1 | Macro F1 | Ghost AP |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 13445 | 0.6416 | 0.8697 | 0.5391 | 0.6656 | 0.7630 | 0.7039 |
| 43 | 13569 | 0.6892 | 0.8864 | 0.5328 | 0.6655 | 0.7658 | 0.7050 |
| 44 | 13950 | 0.7395 | 0.9264 | 0.5413 | 0.6834 | 0.7768 | 0.7256 |

The number of evaluated object clusters differs between seeds because Stage 1 produces seed-dependent point predictions and object clusters.

## Test performance by range

The following values are the mean ± sample standard deviation across seeds. Each seed uses its own validation-selected threshold. Object counts are also summarised across seeds.

| Range | Objects | Ghost precision | Ghost recall | Ghost F1 | Ghost AP |
|---|---:|---:|---:|---:|---:|
| 0-10m | 2325.3333 ± 11.1505 | 0.9186 ± 0.0199 | 0.7664 ± 0.0441 | 0.8348 ± 0.0186 | 0.7763 ± 0.0500 |
| 10-20m | 5266.6667 ± 77.0346 | 0.9625 ± 0.0075 | 0.6063 ± 0.0061 | 0.7440 ± 0.0025 | 0.8104 ± 0.0020 |
| 20-30m | 4628.0000 ± 79.8999 | 0.8284 ± 0.0519 | 0.4835 ± 0.0192 | 0.6105 ± 0.0283 | 0.7083 ± 0.0211 |
| 30-40m | 1316.0000 ± 71.1407 | 0.8142 ± 0.0515 | 0.4042 ± 0.0337 | 0.5389 ± 0.0260 | 0.5610 ± 0.0236 |
| 40-50m | 109.6667 ± 56.5184 | 1.0000 ± 0.0000 | 0.1028 ± 0.0210 | 0.1860 ± 0.0344 | 0.2859 ± 0.1009 |
| 50m+ | 9.0000 ± 10.1489 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | — |

Range-level results show reduced ghost recall at longer distances. Ranges with very few objects, or no positive ghost examples, should be interpreted cautiously; AP is undefined when a range contains no positive examples.

## Interpretation and limitations

- These are object-cluster-level binary classification metrics, not point-level metrics.
- The results should not be presented as directly comparable to published PAGNN numbers unless the object matching, split, and evaluation protocols are aligned.
- The dataset's sequence-disjoint split is retained to avoid frame-level leakage.
- Stage 1 checkpoint selection uses validation loss; Stage 2 checkpoint selection uses validation ghost AP. This is a documented difference in the implemented selection procedure.
- Previously measured Stage 2 graph-forward timing is not complete radar-frame latency. End-to-end timing must include preprocessing, reflector extraction, graph construction, Stage 1 inference, clustering, and Stage 2 inference.
- The current occlusion feature is approximate.
- Standard VoD 3D object labels are not verified multipath/ghost labels and are not used as a substitute for the pending annotated VoD multipath labels.
- Reflection-type/category performance should only be reported after the encoded label fields have been validated against the dataset annotation specification.

## Reproducibility

The three-seed summary and per-seed metrics are retained under `outputs/rgd_multiseed_final/`. Seed-specific checkpoints, cached graphs, and validation/test predictions remain in their experiment output directories.
