#!/usr/bin/env bash
# Stage 1 (point clustering network), three seeds. Finished seeds are skipped. Only needed on a new machine.
set -euo pipefail
cd "$(dirname "$0")/.."; [ -f .venv/bin/activate ] && source .venv/bin/activate; export PYTHONPATH=.
for pair in 42:pagnn_paper_corrected 43:pagnn_paper_seed43 44:pagnn_paper_seed44; do
  seed="${pair%%:*}"; out="outputs/${pair#*:}/stage1"
  if [ -f "$out/best_model.pth" ]; then echo "seed $seed: $out/best_model.pth exists, skipped"; continue; fi
  mkdir -p "$out"
  python -u scripts/train_pagnn_paper_stage1.py --epochs 20 --lr 0.001 --hidden 64 --seed "$seed" --max-train-frames 0 --max-val-frames 0 --output "$out"
done
