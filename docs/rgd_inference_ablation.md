# RGD PAGNN inference-time ablation audit

**Scope:** These are inference-time diagnostic ablations on cached Stage 2 graphs, not separately retrained ablation models.

**Threshold protocol:** Each variant selects its threshold on validation and applies that frozen threshold to test.

**Available seeds:** seed42, seed43

**Seed 44:** Not included because its Stage 2 validation/test cache shards are absent from the transferred lab artifacts.

| Variant | Test ghost F1 | Ghost AP | Macro F1 |
|---|---:|---:|---:|
| full_model | 0.6675 ± 0.0340 | 0.7098 ± 0.0351 | 0.7635 ± 0.0196 |
| no_reflection | 0.6610 ± 0.0303 | 0.7016 ± 0.0287 | 0.7589 ± 0.0172 |
| no_physics | 0.6675 ± 0.0340 | 0.7098 ± 0.0351 | 0.7635 ± 0.0196 |
| no_spatial | 0.5355 ± 0.0107 | 0.3657 ± 0.0100 | 0.2677 ± 0.0053 |

## Interpretation and limitations
- Removing spatial edges causes a major performance reduction in the available runs, indicating that spatial graph information is important to this trained model.
- Removing reflection edges causes a smaller reduction. This is diagnostic evidence, not a separately retrained ablation conclusion.
- The current no_physics variation produces effectively identical results to the full model. It is not an informative physics ablation; do not conclude that physics information is unimportant.
- Only seeds 42 and 43 are included. These results must not be reported as a three-seed ablation.
- The ablation evaluation is distinct from the final three-seed evaluation. Keep the protocols clearly labelled.
