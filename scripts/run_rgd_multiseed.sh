#!/usr/bin/env bash

cd "$HOME/Documents/Deep-Learning-based-Multipath-Ghost-Detection-and-Classification-Approaches-for-Automotive-Radar"
source .venv/bin/activate
export PYTHONPATH=.

echo "RGD multi-seed experiment started: $(date)"

for seed in 43 44
do
    ROOT="outputs/pagnn_paper_seed${seed}"
    mkdir -p "$ROOT/stage1" "$ROOT/logs"

    echo
    echo "======================================================"
    echo "STARTING RGD SEED $seed"
    echo "Output directory: $ROOT"
    echo "======================================================"

    echo "[$(date)] Stage 1 training: seed $seed"

    python -u scripts/train_pagnn_paper_stage1.py \
        --epochs 20 \
        --lr 0.001 \
        --hidden 64 \
        --seed "$seed" \
        --max-train-frames 0 \
        --max-val-frames 0 \
        --output "$ROOT/stage1" \
        > "$ROOT/logs/stage1.log" 2>&1

    STAGE1_STATUS=$?

    if [ "$STAGE1_STATUS" -ne 0 ]; then
        echo "ERROR: Stage 1 failed for seed $seed. See $ROOT/logs/stage1.log"
        break
    fi

    if [ ! -f "$ROOT/stage1/best_model.pth" ]; then
        echo "ERROR: Stage 1 checkpoint missing for seed $seed."
        break
    fi

    echo "[$(date)] Stage 1 completed for seed $seed."
    echo "[$(date)] Stage 2 cache, training and evaluation starting."

    PAGNN_ROOT="$ROOT" PAGNN_SEED="$seed" \
        python -u scripts/run_pagnn_paper_stage2.py all \
        --epochs 20 \
        --lr 0.001 \
        > "$ROOT/logs/stage2.log" 2>&1

    STAGE2_STATUS=$?

    if [ "$STAGE2_STATUS" -ne 0 ]; then
        echo "ERROR: Stage 2 failed for seed $seed. See $ROOT/logs/stage2.log"
        break
    fi

    echo "[$(date)] Seed $seed completed successfully."
done

echo
echo "RGD multi-seed execution finished: $(date)"
echo "Check outputs/pagnn_paper_seed43 and outputs/pagnn_paper_seed44."
