#!/usr/bin/env bash
# Final held-out test. The variant (physics) was chosen on validation; the others are reported for comparison only.
# Repeating it gives the same numbers. Do not change the model or the choice because of this table.
set -euo pipefail
cd "$(dirname "$0")/.."; [ -f .venv/bin/activate ] && source .venv/bin/activate; export PYTHONPATH=.
python -m scripts.improve_rgd_stage2 test --variants old_model no_reflection fix_train physics
python -m scripts.analyse_temporal_consistency --variant physics --split test
echo; echo "FINISHED. Tables: outputs/rgd_stage2_v2/results_test.md and temporal_physics_test.md. old_model: seeds 43 and 44 equal the archived 0.6655 and 0.6834."
