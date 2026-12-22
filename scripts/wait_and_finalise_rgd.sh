#!/usr/bin/env bash

cd "$HOME/Documents/Deep-Learning-based-Multipath-Ghost-Detection-and-Classification-Approaches-for-Automotive-Radar"
source .venv/bin/activate
export PYTHONPATH=.

PID_FILE="outputs/rgd_multiseed.pid"
LOG="outputs/rgd_finaliser.log"

if [ ! -f "$PID_FILE" ]; then
    echo "Missing launcher PID file." >> "$LOG"
    exit 1
fi

PID=$(cat "$PID_FILE")

echo "Waiting for RGD launcher PID $PID: $(date)" >> "$LOG"

while kill -0 "$PID" 2>/dev/null
do
    sleep 300
done

echo "RGD launcher process ended: $(date)" >> "$LOG"

python -u scripts/finalise_rgd_multiseed.py >> "$LOG" 2>&1
STATUS=$?

echo "Final evaluation exit code: $STATUS" >> "$LOG"
echo "Finalisation ended: $(date)" >> "$LOG"
