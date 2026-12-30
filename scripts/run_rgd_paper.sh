#!/usr/bin/env bash
# Adds the exact PAGNN of the publication (step 3 of the project description). Existing models are not trained again.
# The final model stays "physics" (chosen on validation before the test). The test table is for the report only.
set -euo pipefail
cd "$(dirname "$0")/.."; [ -f .venv/bin/activate ] && source .venv/bin/activate; export PYTHONPATH=.
LOG=outputs/rgd_stage2_v2; mkdir -p "$LOG"
echo "##### 1/5 unit tests";             python -m pytest -q tests
echo "##### 2/5 exact occlusion score";  python -u -m scripts.add_paper_occlusion --workers "${WORKERS:-4}"
echo "##### 3/5 training, 3 seeds";      python -u -m scripts.improve_rgd_stage2 train --variants paper paper_rev 2>&1 | tee -a "$LOG/log_train_paper.txt"
echo "##### 4/5 validation table";       python -m scripts.improve_rgd_stage2 compare --variants old_model no_reflection fix_train paper paper_rev physics
echo "##### 5/5 test table";             python -m scripts.improve_rgd_stage2 test --variants old_model no_reflection fix_train paper paper_rev physics
echo; echo "FINISHED. Send the output. physics must still show test ghost_f1 0.813."
