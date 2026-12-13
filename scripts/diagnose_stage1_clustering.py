from pathlib import Path
from collections import Counter
import numpy as np
import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features

SEED = 42
N_FRAMES = 300
TARGET_THRESHOLD = 0.91
AFFINITY_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30,
                       0.40, 0.50, 0.60, 0.70, 0.80]

class UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n)
        self.rank = np.zeros(n, dtype=np.int8)

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1

def clustering_metrics(predicted_clusters, ground_truth_ids):
    # All supplied points must be annotated real/ghost targets.
    contingency = Counter(zip(predicted_clusters, ground_truth_ids))
    pred_counts = Counter(predicted_clusters)
    gt_counts = Counter(ground_truth_ids)

    choose2 = lambda n: n * (n - 1) // 2

    tp = sum(choose2(n) for n in contingency.values())
    pred_pairs = sum(choose2(n) for n in pred_counts.values())
    gt_pairs = sum(choose2(n) for n in gt_counts.values())

    precision = tp / pred_pairs if pred_pairs else 0.0
    recall = tp / gt_pairs if gt_pairs else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)

    return precision, recall, f1, len(pred_counts)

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

ds = RadarGhostDataset(split="val")
rng = np.random.default_rng(SEED)
indices = sorted(rng.choice(len(ds), min(N_FRAMES, len(ds)), replace=False))

results = {
    t: {"tp": 0, "pred": 0, "gt": 0, "components": [],
        "points": 0, "frames": 0}
    for t in AFFINITY_THRESHOLDS
}

with torch.no_grad():
    for frame_number, idx in enumerate(indices, 1):
        sample = ds[idx]
        raw = sample["features"].to(device, dtype=torch.float32)
        labels = sample["labels"]["target_label"].numpy()
        instance_ids = sample["instance_ids"].numpy()

        edge_index, _ = build_radius_knn_graph(raw, k=16, radius=4.0)
        out = model(normalize_radar_features(raw), edge_index)

        target_prob = torch.sigmoid(out["target_logits"]).cpu().numpy()
        affinity_prob = torch.sigmoid(out["affinity_logits"]).cpu().numpy()

        # Predicted target points, restricted to ground-truth annotated
        # targets for this clustering-quality diagnostic.
        selected = (
            (target_prob >= TARGET_THRESHOLD)
            & np.isin(labels, [1, 2])
            & (instance_ids > 0)
        )

        original_indices = np.flatnonzero(selected)
        if len(original_indices) < 2:
            continue

        # Map original point indices to compact cluster indices.
        mapping = np.full(len(labels), -1, dtype=np.int64)
        mapping[original_indices] = np.arange(len(original_indices))

        src = edge_index[0].cpu().numpy()
        dst = edge_index[1].cpu().numpy()

        valid_edges = (
            selected[src] & selected[dst]
        )

        src = mapping[src[valid_edges]]
        dst = mapping[dst[valid_edges]]
        scores = affinity_prob[valid_edges]

        gt_ids = instance_ids[original_indices]

        for threshold in AFFINITY_THRESHOLDS:
            uf = UnionFind(len(original_indices))

            connected = scores >= threshold
            for a, b in zip(src[connected], dst[connected]):
                uf.union(int(a), int(b))

            clusters = np.array([
                uf.find(i) for i in range(len(original_indices))
            ])

            contingency = Counter(zip(clusters, gt_ids))
            pred_counts = Counter(clusters)
            gt_counts = Counter(gt_ids)
            choose2 = lambda n: n * (n - 1) // 2

            r = results[threshold]
            r["tp"] += sum(choose2(n) for n in contingency.values())
            r["pred"] += sum(choose2(n) for n in pred_counts.values())
            r["gt"] += sum(choose2(n) for n in gt_counts.values())
            r["components"].append(len(pred_counts))
            r["points"] += len(original_indices)
            r["frames"] += 1

        if frame_number % 50 == 0:
            print(f"Processed {frame_number}/{len(indices)} frames")

print("\n========== OBJECT CLUSTERING RESULTS ==========")
print(f"{'Threshold':>10} {'Precision':>11} {'Recall':>11} "
      f"{'F1':>10} {'Clusters/frame':>16}")

for threshold, r in results.items():
    p = r["tp"] / r["pred"] if r["pred"] else 0.0
    rec = r["tp"] / r["gt"] if r["gt"] else 0.0
    f1 = 2*p*rec/(p+rec) if p+rec else 0.0
    avg_clusters = np.mean(r["components"]) if r["components"] else 0

    print(f"{threshold:10.2f} {p:11.4f} {rec:11.4f} "
          f"{f1:10.4f} {avg_clusters:16.2f}")

best = max(
    results,
    key=lambda t: (
        2 * results[t]["tp"] /
        max(results[t]["pred"] + results[t]["gt"], 1)
    )
)

print("\nBest validation clustering threshold:", best)
print("This is a diagnostic threshold, not a final test-set result.")
print("No model checkpoints were changed.")
