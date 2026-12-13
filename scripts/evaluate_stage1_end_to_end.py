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
AFFINITY_THRESHOLDS = [0.20, 0.30, 0.40, 0.50]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

ckpt = torch.load(
    "outputs/pagnn_stage1_v2_1000frames/best_model.pth",
    map_location=device,
    weights_only=False,
)
model = PAGNNStage1(input_dim=4, hidden_dim=ckpt["hidden_dim"]).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

ds = RadarGhostDataset(split="val")
rng = np.random.default_rng(SEED)
indices = sorted(rng.choice(len(ds), min(N_FRAMES, len(ds)), replace=False))

results = {
    t: {
        "tp": 0, "fp": 0, "fn": 0,
        "b3p": [], "b3r": [], "b3f1": [],
        "clusters": [], "large_clusters": [],
    }
    for t in AFFINITY_THRESHOLDS
}

with torch.no_grad():
    for frame_no, idx in enumerate(indices, 1):
        sample = ds[idx]
        raw = sample["features"].to(device, dtype=torch.float32)
        labels = sample["labels"]["target_label"].cpu().numpy()
        instance_ids = sample["instance_ids"].cpu().numpy()

        valid = labels >= 0
        gt_target = np.isin(labels, [1, 2]) & valid
        gt_indices = np.flatnonzero(gt_target)

        if len(gt_indices) == 0:
            continue

        # Ground-truth object identity = class + instance ID.
        gt_pairs = np.column_stack(
            [labels[gt_indices], instance_ids[gt_indices]]
        )
        _, gt_ids = np.unique(gt_pairs, axis=0, return_inverse=True)
        gt_sizes = np.bincount(gt_ids)

        edge_index, _ = build_radius_knn_graph(raw, k=16, radius=4.0)
        out = model(normalize_radar_features(raw), edge_index)

        target_prob = torch.sigmoid(out["target_logits"]).cpu().numpy()
        affinity_prob = torch.sigmoid(out["affinity_logits"]).cpu().numpy()

        predicted = (target_prob >= TARGET_THRESHOLD) & valid
        pred_indices = np.flatnonzero(predicted)

        src = edge_index[0].cpu().numpy()
        dst = edge_index[1].cpu().numpy()

        # Map predicted points to compact node indices.
        mapping = np.full(len(labels), -1, dtype=np.int64)
        mapping[pred_indices] = np.arange(len(pred_indices))

        edge_mask = predicted[src] & predicted[dst]
        src_local = mapping[src[edge_mask]]
        dst_local = mapping[dst[edge_mask]]
        edge_scores = affinity_prob[edge_mask]

        for threshold in AFFINITY_THRESHOLDS:
            n = len(pred_indices)

            if n:
                keep = edge_scores >= threshold
                a, b = src_local[keep], dst_local[keep]

                adjacency = coo_matrix(
                    (np.ones(2 * len(a)),
                     (np.concatenate([a, b]), np.concatenate([b, a]))),
                    shape=(n, n),
                ).tocsr()

                _, components = connected_components(
                    adjacency, directed=False, return_labels=True
                )
                component_sizes = np.bincount(components)
                n_clusters = len(component_sizes)
            else:
                components = np.array([], dtype=np.int64)
                component_sizes = np.array([], dtype=np.int64)
                n_clusters = 0

            # Predicted points use their connected component as cluster ID.
            # Missed GT targets each receive a separate singleton cluster.
            pred_cluster_for_gt = np.full(len(gt_indices), -1, dtype=np.int64)
            gt_is_predicted = predicted[gt_indices]

            if gt_is_predicted.any():
                local = mapping[gt_indices[gt_is_predicted]]
                pred_cluster_for_gt[gt_is_predicted] = components[local]

            missed = np.flatnonzero(~gt_is_predicted)
            pred_cluster_for_gt[missed] = n_clusters + np.arange(len(missed))

            # Predicted cluster size includes background false positives.
            predicted_cluster_sizes = np.ones(len(gt_indices), dtype=np.int64)
            if gt_is_predicted.any():
                local = mapping[gt_indices[gt_is_predicted]]
                predicted_cluster_sizes[gt_is_predicted] = component_sizes[
                    components[local]
                ]

            pairs = np.column_stack([pred_cluster_for_gt, gt_ids])
            _, inverse, intersections = np.unique(
                pairs, axis=0, return_inverse=True, return_counts=True
            )
            intersection_per_point = intersections[inverse]

            b3_precision = np.mean(
                intersection_per_point / predicted_cluster_sizes
            )
            b3_recall = np.mean(intersection_per_point / gt_sizes[gt_ids])
            b3_f1 = (
                2 * b3_precision * b3_recall /
                max(b3_precision + b3_recall, 1e-12)
            )

            r = results[threshold]
            r["tp"] += int(np.sum(predicted & gt_target))
            r["fp"] += int(np.sum(predicted & valid & ~gt_target))
            r["fn"] += int(np.sum(~predicted & gt_target))
            r["b3p"].append(b3_precision)
            r["b3r"].append(b3_recall)
            r["b3f1"].append(b3_f1)
            r["clusters"].append(n_clusters)
            r["large_clusters"].append(
                int(np.sum(component_sizes >= 30))
            )

        if frame_no % 50 == 0:
            print(f"Processed {frame_no}/{len(indices)} frames")

print("\n========== END-TO-END STAGE 1 + CLUSTERING ==========")
print(
    f"{'Aff':>5} {'Target-P':>10} {'Target-R':>10} "
    f"{'B3-P':>9} {'B3-R':>9} {'B3-F1':>9} "
    f"{'Clusters/frame':>15} {'Large/frame':>12}"
)

for threshold, r in results.items():
    p = r["tp"] / max(r["tp"] + r["fp"], 1)
    recall = r["tp"] / max(r["tp"] + r["fn"], 1)

    print(
        f"{threshold:5.2f} {p:10.4f} {recall:10.4f} "
        f"{np.mean(r['b3p']):9.4f} "
        f"{np.mean(r['b3r']):9.4f} "
        f"{np.mean(r['b3f1']):9.4f} "
        f"{np.mean(r['clusters']):15.2f} "
        f"{np.mean(r['large_clusters']):12.2f}"
    )

best = max(results, key=lambda t: np.mean(results[t]["b3f1"]))
print("\nBest diagnostic affinity threshold:", best)
print("Target threshold:", TARGET_THRESHOLD)
print("Validation subset:", len(indices), "frames")
print("No model checkpoints changed.")
