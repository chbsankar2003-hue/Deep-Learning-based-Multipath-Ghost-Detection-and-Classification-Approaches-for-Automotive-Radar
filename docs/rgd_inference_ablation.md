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

## Interpretation (corrected)

- **`no_spatial` is not evidence for spatial context.** The model has no self-loops, so without spatial edges every object gets
  an all-zero embedding and the same score. The row equals an "always ghost" predictor: with ghost share p, F1 = 2p/(1+p) and
  AP = p. Seed 42: p = 4890/13445 = 0.3637 gives F1 0.5334, AP 0.3637, macro F1 0.2667.
- **`no_physics` cannot show an effect for most objects.** With one incoming reflection edge the attention weight is always 1,
  and for isolated objects the second EdgeConv erases the attention output.
- **`no_reflection`** lowers F1 by 0.007 and AP by 0.013, but it is limited by the same defect.
- Use the separately retrained variants of `scripts/improve_rgd_stage2.py` for conclusions about components.

## Reproducibility

Results were generated using `scripts/evaluate_pagnn_ablation.py` with the `--root` argument for each seed-specific experiment directory. The detailed per-seed JSON files are retained at each experiment's `stage2/inference_ablation.json`.
