# Multipath Ghost Detection for Automotive Radar with a Physics-Aware Graph Neural Network

Master project, TU Dortmund (RST). PAGNN (Ding et al., Electronics Letters 2026) is implemented in PyTorch, validated on the
Radar Ghost Dataset and adapted to the 3+1D radar data of View-of-Delft (VoD).

## Result on the Radar Ghost Dataset (test, 3 seeds)

| Ghost precision | Ghost recall | Ghost F1 | Ghost AP | mAP | Parameters |
|---|---|---|---|---|---|
| 0.757 ± 0.013 | 0.879 ± 0.010 | **0.813 ± 0.006** | 0.921 ± 0.005 | 0.944 ± 0.002 | 47,972 |

All versions, the comparison with the publication and the limitations: [`docs/RESULTS_RGD.md`](docs/RESULTS_RGD.md).

## Where is the model?

| Part | File |
|---|---|
| Stage 1: groups radar points into objects | `src/models/pagnn_paper.py`, class `PAGNNStage1` |
| **Stage 2: real object or ghost (final model)** | `src/models/pagnn_stage2_v2.py`, class `PAGNNStage2V2` |
| Model versions, training loop, loss, metrics | `src/stage2_training.py` (final version: `physics`) |
| Removal of static points, walls from the Hough transform | `src/geometry/pagnn_preprocessing.py`, `src/geometry/pagnn_hough.py` |
| Point graph, object graph and object features | `src/graph/graph_builder.py`, `src/graph/pagnn_paper_graph.py` |
| Expected ghost positions (2nd and 3rd order) | `src/graph/reflection_hypotheses.py` |
| Dataset loaders | `src/datasets/` |

`PAGNNStage2` in `pagnn_paper.py` is the first version. It is kept for the comparison only.

## Run

```bash
pip install -r requirements.txt
export PYTHONPATH=.
python -m pytest -q tests
bash scripts/run_rgd_stage1.sh   # Stage 1, three seeds (skipped if the checkpoints exist)
bash scripts/run_rgd_final.sh    # graph caches, Stage 2 training, validation
bash scripts/run_rgd_test.sh     # test table and temporal consistency
bash scripts/run_rgd_paper.sh    # version as published, for the comparison
```

`run_rgd_final.sh` and `run_rgd_test.sh` also evaluate the first version (`old_model`), which needs its old checkpoint
`outputs/<seed folder>/stage2/best_model.pth` (`scripts/run_pagnn_paper_stage2.py` trains it).

VoD: `python -m scripts.run_vod_pagnn check` tests loading and walls. Training (`all --labels <folder>`) needs the multipath labels.

## Data

Datasets, checkpoints and `outputs/` are not in Git. Expected locations: `~/Datasets/RadarGhostDataset/original` and
`~/Datasets/View-of-Delft/view_of_delft_PUBLIC(4)/radar_5frames`.

## Status

- [x] Loaders, splits, PAGNN, three seeds, results by range and ghost type, model size, inference time
- [x] Comparison with the publication
- [x] VoD pipeline: compensated Doppler, urban walls, training and evaluation code
- [x] Temporal consistency on the Radar Ghost Dataset (optional step)
- [ ] VoD training and results (waiting for the multipath labels)
- [ ] Report and final presentation

`archive/` contains old prototypes and results that the project no longer uses.
