#!/usr/bin/env bash
# Corrected PAGNN Stage 2, three seeds, VALIDATION only. No Stage 1 training. Safe to restart: finished parts are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."; [ -f .venv/bin/activate ] && source .venv/bin/activate; export PYTHONPATH=.
WORKERS="${WORKERS:-4}"; LOG=outputs/rgd_stage2_v2; mkdir -p "$LOG"
VARIANTS="fix_train no_reflection physics"
echo "##### 1/6 unit tests";              python -m pytest -q tests
echo "##### 2/6 graph caches (longest)";  python -u -m scripts.build_rgd_cache_v2 --workers "$WORKERS" 2>&1 | tee -a "$LOG/log_cache.txt"
echo "##### 3/6 training";                python -u -m scripts.improve_rgd_stage2 train --variants $VARIANTS 2>&1 | tee -a "$LOG/log_train.txt"
echo "##### 4/6 validation table";        python -m scripts.improve_rgd_stage2 compare --variants old_model $VARIANTS | tee "$LOG/log_compare.txt"
echo "##### 5/6 temporal consistency";    python -m scripts.analyse_temporal_consistency --variant physics --split val
echo "##### 6/6 latency and model size";  python -m scripts.measure_rgd_latency outputs/pagnn_paper_corrected physics 300
echo; echo "FINISHED (validation only). Tables: $LOG/results_val.md. old_model must show ghost_f1 0.726."
echo "If physics is the best variant, run once:  bash scripts/run_rgd_test.sh"
