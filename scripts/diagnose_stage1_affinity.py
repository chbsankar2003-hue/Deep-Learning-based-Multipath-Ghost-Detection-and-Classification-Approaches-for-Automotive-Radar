from pathlib import Path
import numpy as np
import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features

SEED = 42
N_FRAMES = 300
TARGET_THRESHOLD = 0.91

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

checkpoint_path = Path("outputs/pagnn_stage1_v2_1000frames/best_model.pth")
ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

model = PAGNNStage1(input_dim=4, hidden_dim=ckpt["hidden_dim"]).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

ds = RadarGhostDataset(split="val")
rng = np.random.default_rng(SEED)
indices = sorted(rng.choice(len(ds), min(N_FRAMES, len(ds)), replace=False))

all_probs = []
all_targets = []
predicted_affinity_probs = []
stats = {
    "frames": 0,
    "target_points": 0,
    "predicted_points": 0,
    "edges": 0,
}

with torch.no_grad():
    for count, idx in enumerate(indices, 1):
        sample = ds[idx]
        raw = sample["features"].to(device, dtype=torch.float32)
        targets = sample["labels"]["stage1_target"].to(device)
        instance_ids = sample["instance_ids"].to(device)

        edge_index, _ = build_radius_knn_graph(raw, k=16, radius=4.0)
        out = model(normalize_radar_features(raw), edge_index)

        target_prob = torch.sigmoid(out["target_logits"])
        predicted = target_prob >= TARGET_THRESHOLD

        stats["frames"] += 1
        stats["target_points"] += int((targets == 1).sum())
        stats["predicted_points"] += int(predicted.sum())
        stats["edges"] += edge_index.shape[1]

        if edge_index.shape[1] == 0:
            continue

        src, dst = edge_index
        valid = (
            (targets[src] == 1)
            & (targets[dst] == 1)
            & (instance_ids[src] > 0)
            & (instance_ids[dst] > 0)
        )

        if valid.any():
            probs = torch.sigmoid(out["affinity_logits"])[valid].cpu().numpy()
            same = (instance_ids[src] == instance_ids[dst])[valid].cpu().numpy()
            all_probs.append(probs)
            all_targets.append(same)

        # Affinity scores on edges whose endpoints Stage 1 predicts as targets.
        pred_edges = predicted[src] & predicted[dst]
        if pred_edges.any():
            predicted_affinity_probs.append(
                torch.sigmoid(out["affinity_logits"])[pred_edges].cpu().numpy()
            )

        if count % 50 == 0:
            print(f"Processed {count}/{len(indices)} frames")

if not all_probs:
    raise RuntimeError("No valid affinity edges found.")

p = np.concatenate(all_probs)
y = np.concatenate(all_targets).astype(bool)

print("\n========== DATA SUMMARY ==========")
for k, v in stats.items():
    print(f"{k}: {v}")
print("Ground-truth target-pair edges:", len(y))
print("Same-instance edges:", int(y.sum()))
print("Different-instance edges:", int((~y).sum()))
print("Same-instance proportion:", round(float(y.mean()), 4))

print("\n========== AFFINITY THRESHOLD SWEEP ==========")
print(f"{'Threshold':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")

results = []
for threshold in np.arange(0.1, 1.0, 0.05):
    pred = p >= threshold
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    results.append((f1, threshold, precision, recall))
    print(f"{threshold:10.2f} {precision:10.4f} {recall:10.4f} {f1:10.4f}")

best = max(results)
print("\nBest edge-level F1:")
print("threshold:", round(best[1], 3))
print("precision:", round(best[2], 4))
print("recall:", round(best[3], 4))
print("F1:", round(best[0], 4))

print("\n========== AFFINITY SCORE DISTRIBUTION ==========")
for name, values in [
    ("GT target-pair edges", p),
    ("GT same-instance edges", p[y]),
    ("GT different-instance edges", p[~y]),
]:
    print(
        f"{name:28s}: "
        f"mean={values.mean():.4f}, "
        f"median={np.median(values):.4f}, "
        f"p10={np.percentile(values, 10):.4f}, "
        f"p90={np.percentile(values, 90):.4f}"
    )

if predicted_affinity_probs:
    q = np.concatenate(predicted_affinity_probs)
    print(
        "\nPredicted-target edge scores:",
        "count =", len(q),
        "| mean =", round(float(q.mean()), 4),
        "| median =", round(float(np.median(q)), 4),
        "| p90 =", round(float(np.percentile(q, 90)), 4)
    )
else:
    print("\nNo edges between predicted target points were found.")

print("\nDiagnostic complete. No checkpoint or model files changed.")
