# Deep Learning-based Multipath Ghost Detection and Classification for Automotive Radar

TU Dortmund Master Project

## Objective

Implement and evaluate a Physics-Aware Graph Neural Network (PAGNN) for detecting multipath ghost targets in automotive radar point clouds.

The project follows the assigned workflow:
1. Study radar multipath and the PAGNN publication.
2. Build data loaders, scenario/sequence-disjoint splits, and evaluation tools for the Radar Ghost Dataset and View-of-Delft (VoD).
3. Reproduce and validate PAGNN on the Radar Ghost Dataset.
4. Adapt the method to VoD 3+1D radar data and moving-ego-vehicle measurements, including ego-motion-compensated Doppler and urban reflector extraction.
5. Train with three random seeds; select hyperparameters using validation data only; report precision, recall, F1 for the multipath class by range, model size, and inference time.
6. Document results in an IEEE-format report and final presentation.

## Planned repository structure

```text
.
├── configs/             # Experiment and dataset configurations
├── docs/                # Notes, literature review, setup and experiment records
├── scripts/             # Data inspection, preprocessing and experiment scripts
├── src/
│   ├── data/            # Dataset readers and preprocessing
│   ├── geometry/        # Reflector extraction and multipath geometry
│   ├── models/          # PAGNN modules
│   ├── training/        # Training and validation
│   └── evaluation/      # Metrics and analysis
├── tests/               # Unit and integration tests
├── outputs/             # Local-only experiment outputs (not committed)
├── README.md
└── .gitignore
```

## Important data policy

Do not commit datasets, raw/processed point clouds, labels supplied with the dataset, credentials, or large model checkpoints to this repository. The dataset is stored separately on the university lab PC. Follow the supervisor's instructions and obtain/confirm the required dataset permission before using or redistributing it.

## Environment

Record the exact Python, PyTorch, CUDA runtime, NVIDIA driver, spconv, OpenPCDet commit, and package versions used for every experiment. Do not assume that the home and lab machines have identical GPU environments.

## Current status

- [x] Dataset inspection and split handling for Radar Ghost Dataset.
- [x] Stage 1 point-level target and affinity model.
- [x] Stage 2 physics-aware object graph model.
- [x] Three Stage 2 training seeds.
- [x] Spatial baseline and physics-aware model comparison.
- [x] Validation-only operating threshold selection.
- [x] Locked three-seed test evaluation.
- [x] VoD temporal radar loader and split-leakage audit.
- [x] VoD calibration, object association and reflector-candidate pipeline.
- [x] Final experimental metrics and repository updates.
- [ ] Complete IEEE-format project report.
- [ ] Complete final project presentation.

## Final implementation and experimental results

### Implemented pipeline

The project contains a two-stage radar multipath-ghost detection pipeline:

1. **Stage 1 — point-level target and affinity prediction:** an EdgeConv-based graph network predicts target points and point affinities.
2. **Stage 2 — physics-aware object graph classification:** object-level graph features and reflection-geometry cues are used to classify background, real-object and multipath-ghost points.
3. **Evaluation:** point-level end-to-end evaluation reports per-class precision, recall and F1, ghost performance by range, model parameter counts and pipeline latency.

The Stage 1 checkpoint is shared across the three Stage 2 random seeds. Thus, the reported three-seed variation is for Stage 2 training, not three independently trained end-to-end pipelines.

### Selected operating point

The operating thresholds were selected using the validation split across three Stage 2 seeds:

- Target threshold: `0.94`
- Affinity threshold: `0.50`

These thresholds were then locked for the final test evaluation. The test split was not used for threshold selection.

### Final held-out test results

All 9,093 test frames were evaluated for each of the three Stage 2 seeds.

| Metric | Mean ± population standard deviation |
|---|---:|
| Multipath-ghost precision | 0.5795 ± 0.0327 |
| Multipath-ghost recall | 0.5595 ± 0.0128 |
| Multipath-ghost F1 | **0.5686 ± 0.0140** |
| Macro F1 | **0.8179 ± 0.0069** |
| Pipeline latency | 25.47 ± 0.26 ms/frame |

The combined model contains 88,709 trainable parameters: 30,146 in Stage 1 and 58,563 in Stage 2. Reported latency includes reflector/wall extraction and CUDA inference on the evaluation machine; it should not be interpreted as hardware-independent latency.

Detailed machine-readable summaries are saved as:

- `outputs/final_project_results/locked_threshold_validation_summary.json`
- `outputs/final_project_results/locked_threshold_test_summary.json`

These result files are small and can be version-controlled. Datasets, checkpoints and other generated training outputs remain excluded from Git.

### View-of-DelFT (VoD) integration

The VoD work includes a temporal radar data loader, split-leakage filtering, calibration-based radar-to-camera transformation, association of radar points with annotated 3D objects, and heuristic static-reflector/line-candidate extraction.

**Important limitation:** the VoD annotations used here are ordinary 3D object annotations, not verified multipath-ghost labels. Therefore, the VoD integration is reported as a temporal data and geometry pipeline, not as a supervised ghost-detection benchmark. Extracted reflector lines are heuristic candidates and are not claimed to be verified physical walls.

### Reproducibility and interpretation

The final test metrics are point-level end-to-end results. They must not be confused with object-level training-selection scores or conditional metrics computed only on ground-truth target points. The reported three-seed statistics describe the three Stage 2 seeds using the same Stage 1 checkpoint.
