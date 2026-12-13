import numpy as np
import torch

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import (
    confusion_matrix, classification_report,
    balanced_accuracy_score, accuracy_score
)

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features
from src.models.pagnn_stage2 import PAGNNStage2

SEED = 43
N_FRAMES = 300
TARGET_THRESHOLD = 0.91
AFFINITY_THRESHOLD = 0.40

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

s1ckpt = torch.load(
    "outputs/pagnn_stage1_v2_1000frames/best_model.pth",
    map_location=device, weights_only=False
)
stage1 = PAGNNStage1(4, s1ckpt["hidden_dim"]).to(device)
stage1.load_state_dict(s1ckpt["model_state_dict"])
stage1.eval()

s2ckpt = torch.load(
    "outputs/pagnn_stage2_spatial_expanded_best.pth",
    map_location=device, weights_only=False
)
stage2 = PAGNNStage2(
    input_dim=s2ckpt["input_dim"],
    hidden_dim=s2ckpt["hidden_dim"]
).to(device)
stage2.load_state_dict(s2ckpt["model_state_dict"])
stage2.eval()

def make_graph(sample):
    raw = sample["features"].to(device, dtype=torch.float32)
    labels = sample["labels"]["target_label"].cpu().numpy()

    with torch.no_grad():
        edges, _ = build_radius_knn_graph(raw, k=16, radius=4.0)
        out = stage1(normalize_radar_features(raw), edges)
        target_prob = torch.sigmoid(out["target_logits"]).cpu().numpy()
        affinity_prob = torch.sigmoid(out["affinity_logits"]).cpu().numpy()

    predicted = target_prob >= TARGET_THRESHOLD
    indices = np.flatnonzero(predicted)
    if len(indices) == 0:
        return None

    mapping = np.full(len(labels), -1, dtype=np.int64)
    mapping[indices] = np.arange(len(indices))

    src, dst = edges[0].cpu().numpy(), edges[1].cpu().numpy()
    keep = predicted[src] & predicted[dst] & (
        affinity_prob >= AFFINITY_THRESHOLD
    )
    a, b = mapping[src[keep]], mapping[dst[keep]]
    n = len(indices)

    adjacency = coo_matrix(
        (np.ones(2 * len(a)),
         (np.concatenate([a, b]), np.concatenate([b, a]))),
        shape=(n, n)
    ).tocsr()

    _, clusters = connected_components(
        adjacency, directed=False, return_labels=True
    )

    points = raw.cpu().numpy()
    X, Y, purities = [], [], []

    for cluster in np.unique(clusters):
        members = indices[clusters == cluster]
        pts = points[members]
        labs = labels[members]
        labs = labs[labs >= 0]
        if len(labs) == 0:
            continue

        counts = np.bincount(labs.astype(int), minlength=3)
        label = int(np.argmax(counts))
        purity = counts[label] / counts.sum()

        x, y, vr = pts[:, 0], pts[:, 1], pts[:, 2]
        amp = np.log1p(np.maximum(pts[:, 3], 0))

        X.append([
            np.mean(x)/80, np.mean(y)/80,
            np.std(x)/20, np.std(y)/20,
            np.mean(vr)/45, np.std(vr)/20,
            np.mean(amp)/20, np.std(amp)/5,
            np.log1p(len(members))/5,
            (np.max(x)-np.min(x))/20,
            (np.max(y)-np.min(y))/20,
        ])
        Y.append(label)
        purities.append(purity)

    keep = np.asarray(purities) >= 0.60
    X = np.asarray(X, dtype=np.float32)[keep]
    Y = np.asarray(Y, dtype=np.int64)[keep]

    if len(X) == 0:
        return None

    positions = X[:, :2] * 80
    velocities = X[:, 4] * 45
    es, ed, ea = [], [], []

    if len(X) > 1:
        distances = np.linalg.norm(
            positions[:, None, :] - positions[None, :, :], axis=2
        )
        for i in range(len(X)):
            neighbours = [
                j for j in np.argsort(distances[i])
                if j != i and distances[i, j] <= 35.0
            ][:8]
            for j in neighbours:
                dx, dy = positions[j] - positions[i]
                dv = velocities[j] - velocities[i]
                es.append(j)
                ed.append(i)
                ea.append([dx/35.0, dy/35.0, dv/45.0])

    if es:
        ei = torch.tensor([es, ed], dtype=torch.long, device=device)
        ea = torch.tensor(ea, dtype=torch.float32, device=device)
    else:
        ei = torch.empty((2, 0), dtype=torch.long, device=device)
        ea = torch.empty((0, 3), dtype=torch.float32, device=device)

    return (
        torch.tensor(X, dtype=torch.float32, device=device),
        torch.tensor(Y, dtype=torch.long, device=device),
        ei, ea
    )

ds = RadarGhostDataset(split="val")
rng = np.random.default_rng(SEED)
indices = sorted(rng.choice(len(ds), min(N_FRAMES, len(ds)), replace=False))

all_true, all_pred = [], []
usable = 0

with torch.no_grad():
    for number, idx in enumerate(indices, 1):
        graph = make_graph(ds[idx])
        if graph is not None:
            X, Y, ei, ea = graph
            pred = stage2(X, ei, ea).argmax(dim=1)
            all_true.extend(Y.cpu().numpy())
            all_pred.extend(pred.cpu().numpy())
            usable += 1

        if number % 50 == 0:
            print(f"Evaluated {number}/{len(indices)} frames")

if not all_true:
    raise RuntimeError("No validation objects generated.")

names = ["background", "real", "ghost"]
cm = confusion_matrix(all_true, all_pred, labels=[0, 1, 2])

print("\n========== STAGE 2 CHECKPOINT EVALUATION ==========")
print("Checkpoint epoch:", s2ckpt["epoch"])
print("Checkpoint selection macro-F1:", s2ckpt["macro_f1"])
print("Validation frames sampled:", len(indices))
print("Usable frames:", usable)
print("Total evaluated objects:", len(all_true))

print("\nConfusion matrix (rows=true, columns=predicted):")
print("                 predicted")
print("                 background   real   ghost")
for name, row in zip(names, cm):
    print(f"{name:14s}", row)

print("\nPer-class metrics:")
print(classification_report(
    all_true, all_pred, labels=[0, 1, 2],
    target_names=names, digits=4, zero_division=0
))

print("Accuracy:", round(accuracy_score(all_true, all_pred), 4))
print("Balanced accuracy:", round(
    balanced_accuracy_score(all_true, all_pred), 4
))

print("\nGhost errors:")
print("Ghosts missed as background:", int(cm[2, 0]))
print("Ghosts mistaken as real:", int(cm[2, 1]))
print("Non-ghosts mistaken as ghosts:", int(cm[0, 2] + cm[1, 2]))

print("\nEvaluation completed. No model files changed.")
