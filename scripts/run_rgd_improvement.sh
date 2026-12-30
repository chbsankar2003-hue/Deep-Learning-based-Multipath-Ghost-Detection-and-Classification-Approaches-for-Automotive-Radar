#!/usr/bin/env bash
# Corrected Stage 2: diagnose -> augment caches -> train 5 variants x 3 seeds -> validation table. Never touches the test metrics.
# Safe to re-run: finished shards and models are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."; export PYTHONPATH=.
mkdir -p outputs/rgd_stage2_v2
for step in diagnose augment train compare; do
  echo "########## $step"; python -u -m scripts.improve_rgd_stage2 "$step" 2>&1 | tee "outputs/rgd_stage2_v2/log_$step.txt"
done
