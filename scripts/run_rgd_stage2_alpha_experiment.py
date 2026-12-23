import importlib.util
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
from sklearn.metrics import precision_recall_curve

RUNNER_PATH = PROJECT / "scripts/run_pagnn_paper_stage2.py"

spec = importlib.util.spec_from_file_location("pagnn_stage2_experiment", RUNNER_PATH)
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)

# Reuse the original seed-42 cached graphs, but save the new experiment separately.
runner.ROOT = (PROJECT / "outputs/pagnn_paper_corrected").resolve()
experiment_root = (
    PROJECT / "outputs/rgd_improvement/seed42_alpha050_gamma2"
).resolve()
runner.STAGE2_ROOT = experiment_root / "stage2"
runner.SEED = 42

runner.STAGE2_ROOT.mkdir(parents=True, exist_ok=True)

# Change only alpha. Keep gamma, architecture, optimiser and learning rate fixed.
original_focal_loss = runner.focal_loss

def neutral_focal_loss(logits, targets):
    return original_focal_loss(
        logits, targets, alpha=0.50, gamma=2.0
    )

runner.focal_loss = neutral_focal_loss

print("=" * 75)
print("STAGE 2 IMPROVEMENT EXPERIMENT")
print("=" * 75)
print("Baseline: seed 42, alpha=0.75, gamma=2.0")
print("Candidate: seed 42, alpha=0.50, gamma=2.0")
print("Architecture: unchanged")
print("Stage 1: frozen; existing graph caches reused")
print("Training: 20 epochs, Adam, learning rate 1e-3")
print("Evaluation: validation only")
print("Experiment output:", experiment_root)

# Train Stage 2 from a fresh initialisation.
runner.train(epochs=20, lr=1e-3)

# Load the best validation-AP checkpoint.
checkpoint_path = runner.STAGE2_ROOT / "best_model.pth"
checkpoint = torch.load(
    checkpoint_path,
    map_location=runner.DEVICE,
    weights_only=False,
)

model = runner.create_stage2().to(runner.DEVICE)
model.load_state_dict(checkpoint["model"])
model.eval()

# Collect validation predictions only.
records = runner.valid_records(runner.load_records("val"))
y, p, ranges, elapsed, frames = runner.collect_predictions(
    model,
    records,
    checkpoint["feature_mean"],
    checkpoint["feature_std"],
)

# Select the F1 threshold using validation data only.
precision, recall, thresholds = precision_recall_curve(y, p)

if len(thresholds):
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    best_index = int(np.nanargmax(f1_values))
    threshold = float(thresholds[best_index])
else:
    threshold = 0.5

metrics = runner.calculate_metrics(y, p, threshold)

np.savez_compressed(
    runner.STAGE2_ROOT / "val_predictions.npz",
    labels=y,
    probabilities=p,
    ranges=ranges,
)

result = {
    "experiment": "seed42_alpha050_gamma2",
    "seed": 42,
    "alpha": 0.50,
    "gamma": 2.0,
    "epochs": 20,
    "best_checkpoint_epoch": int(checkpoint["epoch"]),
    "validation": metrics,
    "validation_graph_forward_seconds": float(elapsed),
    "validation_graphs_processed": int(frames),
    "test_data_used": False,
}

(runner.STAGE2_ROOT / "val_evaluation.json").write_text(
    json.dumps(result, indent=2)
)

# Compare against the already completed seed-42 baseline.
baseline_path = (
    PROJECT / "outputs/rgd_multiseed_final/seed42_final_metrics.json"
)
baseline = json.loads(baseline_path.read_text())["validation"]

print("\n" + "=" * 75)
print("VALIDATION COMPARISON — BASELINE VS CANDIDATE")
print("=" * 75)

print(f"{'Metric':<25} {'Baseline':>12} {'Candidate':>12} {'Change':>12}")

for key, label in [
    ("precision_ghost", "Ghost precision"),
    ("recall_ghost", "Ghost recall"),
    ("f1_ghost", "Ghost F1"),
    ("macro_f1", "Macro F1"),
    ("average_precision_ghost", "Ghost AP"),
]:
    old = float(baseline[key])
    new = float(metrics[key])
    print(
        f"{label:<25} {old:>12.4f} {new:>12.4f} {new-old:>+12.4f}"
    )

print(f"\nBaseline threshold: {baseline['threshold']:.4f}")
print(f"Candidate threshold: {threshold:.4f}")
print(f"Candidate best epoch: {checkpoint['epoch']}")
print(f"Candidate validation objects: {len(y)}")
print(f"Candidate graph-forward time: {elapsed:.3f}s")

print("\nSaved candidate checkpoint:", checkpoint_path)
print("Saved validation results:", runner.STAGE2_ROOT / "val_evaluation.json")
print("Test data accessed: NO")
print("=" * 75)
