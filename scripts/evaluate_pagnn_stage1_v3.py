import csv
from pathlib import Path

import numpy as np
import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1_v3 import (
    PAGNNStage1V3,
    normalize_radar_features,
)


CHECKPOINT = "outputs/pagnn_stage1_v3_1000frames/best_model.pth"
OUTPUT_DIR = Path("outputs/pagnn_stage1_v3_1000frames")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)
print("Loading checkpoint:", CHECKPOINT)

checkpoint = torch.load(
    CHECKPOINT,
    map_location=device,
    weights_only=False
)

model = PAGNNStage1V3(
    input_dim=4,
    hidden_dim=checkpoint["hidden_dim"]
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])
print("Checkpoint validation metrics:", checkpoint["val_metrics"])

dataset = RadarGhostDataset(split="val")

all_probabilities = []
all_targets = []

total_frames = len(dataset)

with torch.no_grad():

    for i in range(total_frames):

        sample = dataset[i]

        raw = sample["features"].to(
            device,
            dtype=torch.float32
        )

        targets = sample["labels"]["stage1_target"].to(device)

        edge_index, _ = build_radius_knn_graph(
            raw,
            k=checkpoint["k"],
            radius=checkpoint["radius"]
        )

        output = model(
            normalize_radar_features(raw),
            edge_index
        )

        probabilities = torch.sigmoid(
            output["target_logits"]
        )

        valid = targets >= 0

        all_probabilities.append(
            probabilities[valid].cpu().numpy()
        )

        all_targets.append(
            (targets[valid] == 1).cpu().numpy()
        )

        if (i + 1) % 500 == 0 or i + 1 == total_frames:
            print(f"Processed {i + 1}/{total_frames} validation frames")

probabilities = np.concatenate(all_probabilities).astype(np.float32)
targets = np.concatenate(all_targets).astype(np.uint8)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

np.save(
    OUTPUT_DIR / "validation_probabilities.npy",
    probabilities
)

np.save(
    OUTPUT_DIR / "validation_targets.npy",
    targets
)

def calculate_metrics(threshold):

    predictions = probabilities >= threshold

    tp = int(np.sum(predictions & (targets == 1)))
    fp = int(np.sum(predictions & (targets == 0)))
    fn = int(np.sum((~predictions) & (targets == 1)))
    tn = int(np.sum((~predictions) & (targets == 0)))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        2 * precision * recall /
        max(precision + recall, 1e-12)
    )

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


print("\n========== FULL VALIDATION RESULTS ==========")
print("Frames:", total_frames)
print("Valid points:", len(targets))
print("Positive points:", int(targets.sum()))
print("Negative points:", int((targets == 0).sum()))

results = []

for threshold in [0.50, 0.75, 0.85, 0.90, 0.91, 0.95, 0.99]:
    result = calculate_metrics(threshold)
    results.append(result)

    print(
        f"\nThreshold: {threshold:.2f}"
        f"\nPrecision: {result['precision']:.6f}"
        f"\nRecall:    {result['recall']:.6f}"
        f"\nF1:        {result['f1']:.6f}"
        f"\nTP: {result['tp']:,}"
        f" | FP: {result['fp']:,}"
        f" | FN: {result['fn']:,}"
        f" | TN: {result['tn']:,}"
    )

# Validation-only threshold sweep.
sweep_results = [
    calculate_metrics(float(t))
    for t in np.arange(0.05, 1.00, 0.01)
]

best = max(sweep_results, key=lambda x: x["f1"])

print("\n========== BEST VALIDATION THRESHOLD ==========")
for key, value in best.items():
    print(f"{key}: {value}")

csv_path = OUTPUT_DIR / "full_validation_threshold_results.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(sweep_results[0].keys())
    )
    writer.writeheader()
    writer.writerows(sweep_results)

print("\nSaved probabilities and targets.")
print("Saved threshold results:", csv_path)
print("\nFULL VALIDATION EVALUATION COMPLETE.")
