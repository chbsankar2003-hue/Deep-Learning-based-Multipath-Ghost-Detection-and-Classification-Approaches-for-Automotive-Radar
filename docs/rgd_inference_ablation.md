# RGD PAGNN inference-time ablation study

## Experimental scope

This experiment evaluates inference-time diagnostic ablations using the trained Stage 2 checkpoint and cached validation/test object graphs for seeds 42, 43 and 44. Each variant's decision threshold is selected on its validation predictions and then frozen for test evaluation. These are not separately retrained ablation models.

## Three-seed test results

| Variant | Ghost F1 (mean ± sample std) | Ghost AP (mean ± sample std) | Macro F1 (mean ± sample std) |
|---|---:|---:|---:|
| full_model | 0.6715 ± 0.0103 | 0.7115 ± 0.0122 | 0.7685 ± 0.0073 |
| no_reflection | 0.6641 ± 0.0103 | 0.6986 ± 0.0077 | 0.7633 ± 0.0069 |
| no_physics | 0.6715 ± 0.0103 | 0.7115 ± 0.0122 | 0.7685 ± 0.0073 |
| no_spatial | 0.5322 ± 0.0054 | 0.3626 ± 0.0050 | 0.2661 ± 0.0027 |

## Per-seed test ghost F1

| Variant | Seed 42 | Seed 43 | Seed 44 |
|---|---:|---:|---:|
| full_model | 0.6656 | 0.6655 | 0.6834 |
| no_reflection | 0.6573 | 0.6590 | 0.6760 |
| no_physics | 0.6656 | 0.6655 | 0.6834 |
| no_spatial | 0.5334 | 0.5263 | 0.5369 |

## Interpretation

- Removing spatial edges substantially reduces ghost F1 and average precision. Spatial graph context is therefore important for this trained model.
- Removing reflection edges produces a smaller reduction in the measured metrics. This is an inference-time result and does not establish the full contribution of reflection modelling during training.
- The `no_physics` inference ablation sets the physics-consistency input to zero without retraining the model. A separate physics audit found that the consistency values and learned physics biases vary across reflection edges, and that zeroing the input changes some Stage 2 logits. However, the changes did not alter the reported test AP or F1 values for these three seeds. Therefore, this experiment shows no measurable change in the reported metrics under this inference-time intervention; it does not show that the physics component is inactive or unimportant. A separately retrained no-physics model would be needed for a stronger causal comparison.
- These results are diagnostic inference-time ablations. A causal comparison of component contributions would require separately retrained ablation models.

## Reproducibility

Results were generated using `scripts/evaluate_pagnn_ablation.py` with the `--root` argument for each seed-specific experiment directory. The detailed per-seed JSON files are retained at each experiment's `stage2/inference_ablation.json`.
