from pathlib import Path
from collections import Counter

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features

SEED = 42
N_FRAMES = 300
TARGET_THRESHOLD = 0.91
AFFINITY_THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

checkpoint = torch.load(
    "outputs/pagnn_stage1_v2_1000frames/best_model.pth",
    map_location=device,
    weights_only=False
)

model = PAGNNStage1(input_dim=4, hidden_dim=checkpoint["hidden_dim"]).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

dataset = RadarGhostDataset(split="val")
rng = np.random.default_rng(SEED)
indices = sorted(rng.choice(len(dataset), min(N_FRAMES, len(dataset)), replace=False))

results = {
    t: {
        "b3_precision": [],
        "b3_recall": [],
        "target_recall": [],
        "clusters": [],
        "cluster_sizes": [],
        "large_clusters": [],
    }
    for t in AFFINITY_THRESHOLDS
}

def evaluate_clusters(gt_ids, pred_ids):
    # B-cubed precision and recall, calculated over all valid points.
    _, gt_inverse = np.unique(gt_ids, return_inverse=True)
    _, pred_inverse = np.unique(pred_ids, return_inverse=True)

    pairs = np.stack([pred_inverse, gt_inverse], axis=1)
    _, inverse, counts = np.unique(
        pairs, axis=0, return_inverse=True, return_counts=True
    )

    intersection = counts[inverse]
    pred_sizes = np.bincount(pred_inverse)
    gt_sizes = np.bincount(gt_inverse)

    precision = np.mean(intersection / pred_sizes[pred_inverse])
    recall = np.mean(intersection / gt_sizes[gt_inverse])

    return precision, recall


with torch.no_grad():
    for frame_number, idx in enumerate(indices, 1):
        sample = dataset[idx]

        raw = sample["features"].to(device, dtype=torch.float32)
        labels = sample["labels"]["target_label"].numpy()
        stage1_targets = sample["labels"]["stage1_target"].numpy()
        instance_ids = sample["instance_ids"].numpy()

        valid = stage1_targets >= 0
        if not valid.any():
            continue

        edge_index, _ = build_radius_knn_graph(raw, k=16, radius=4.0)
        output = model(normalize_radar_features(raw), edge_index)

        target_prob = torch.sigmoid(output["target_logits"]).cpu().numpy()
        affinity_prob = torch.sigmoid(output["affinity_logits"]).cpu().numpy()

        predicted = target_prob >= TARGET_THRESHOLD
        source = edge_index[0].cpu().numpy()
        destination = edge_index[1].cpu().numpy()

        # Ground-truth object identity; background points are individual objects.
        gt_ids = np.arange(len(labels), dtype=np.int64) + 1
        gt_target = (labels == 1) | (labels == 2)
        gt_ids[gt_target] = (
            instance_ids[gt_target] * 10
            + (labels[gt_target] == 2).astype(np.int64)
            + 1_000_000_000
        )

        for threshold in AFFINITY_THRESHOLDS:
            selected = (
                predicted[source]
                & predicted[destination]
                & (affinity_prob >= threshold)
            )

            pred_indices = np.flatnonzero(predicted)
            point_to_local = np.full(len(labels), -1, dtype=np.int64)
            point_to_local[pred_indices] = np.arange(len(pred_indices))

            src = point_to_local[source[selected]]
            dst = point_to_local[destination[selected]]

            n = len(pred_indices)

            if n:
                adjacency = coo_matrix(
                    (np.ones(2 * len(src)),
                     (np.concatenate([src, dst]), np.concatenate([dst, src]))),
                    shape=(n, n)
                ).tocsr()

                _, components = connected_components(
                    adjacency, directed=False, return_labels=True
                )

                # Give every predicted-background point its own cluster.
                pred_ids = np.arange(len(labels), dtype=np.int64) + n + 1
                pred_ids[pred_indices] = components
            else:
                pred_ids = np.arange(len(labels), dtype=np.int64)

            p, r = evaluate_clusters(gt_ids[valid], pred_ids[valid])

            sizes = np.bincount(components) if n else np.array([])
            result = results[threshold]

            result["b3_precision"].append(p)
            result["b3_recall"].append(r)
            result["target_recall"].append(
                np.sum(predicted & gt_target) / max(np.sum(gt_target), 1)
            )
            result["clusters"].append(len(sizes))
            result["cluster_sizes"].append(np.mean(sizes) if len(sizes) else 0)
            result["large_clusters"].append(
                np.sum(sizes >= 30) if len(sizes) else 0
            )

        if frame_number % 50 == 0:
            print(f"Processed {frame_number}/{len(indices)} frames")


print("\n========== OBJECT CLUSTER EVALUATION ==========")
print(
    f"{'Affinity':>9} {'B3-P':>9} {'B3-R':>9} "
    f"{'Target-R':>10} {'Clusters/frame':>16} "
    f"{'Mean size':>11} {'Clusters >=30':>15}"
)

for threshold, result in results.items():
    print(
        f"{threshold:9.2f} "
        f"{np.mean(result['b3_precision']):9.4f} "
        f"{np.mean(result['b3_recall']):9.4f} "
        f"{np.mean(result['target_recall']):10.4f} "
        f"{np.mean(result['clusters']):16.2f} "
        f"{np.mean(result['cluster_sizes']):11.2f} "
        f"{np.mean(result['large_clusters']):15.2f}"
    )

print("\nDiagnostic completed. No checkpoint or model files changed.")
