# Development workflow: personal laptop

## Development environment

The current development machine is the personal Ubuntu laptop.

- Project repository: local Git working copy.
- Python environment: project `.venv`.
- VoD public dataset: `~/Datasets/View-of-Delft/view_of_delft_PUBLIC(4)`.
- Radar Ghost Dataset: stored separately from the Git repository.
- Training outputs, checkpoints and generated datasets: local-only.

The project can be developed and validated locally. Do not assume that
the laptop and university lab PC have identical environments.

## Source control and data policy

Keep source code, tests, configuration, documentation and permitted small
result summaries in Git.

Never commit:
- Raw or processed datasets.
- Dataset-provided labels or manager-provided annotations.
- Credentials or private access information.
- Large training checkpoints or generated point clouds.

The dataset must remain outside the repository. Confirm dataset-use and
publication permissions with the supervisor. Ask before making project
code or derived results public because the assignment states that rights
to collected project data and duties pass to the chair.

## Current local workflow

Activate the project environment:

```bash
cd ~/Documents/Deep-Learning-based-Multipath-Ghost-Detection-and-Classification-Approaches-for-Automotive-Radar
source .venv/bin/activate
```

Run tests before committing changes:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

Run the VoD data and geometry preparation pipeline (train and validation splits only):

```bash
PYTHONPATH=. python scripts/run_vod_pipeline.py
```

## Current View-of-DelFT dataset location

The public View-of-DelFT dataset is stored outside the repository:

`~/Datasets/View-of-Delft/view_of_delft_PUBLIC(4)/`

The temporal radar data root is:

`~/Datasets/View-of-Delft/view_of_delft_PUBLIC(4)/radar_5frames/`

Do not commit the dataset to Git. Supervised VoD multipath-ghost training
requires the manager-provided verified multipath annotations.
