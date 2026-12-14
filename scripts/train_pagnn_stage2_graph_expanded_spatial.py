import numpy as np
import torch
import torch.nn.functional as F

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features
from src.models.pagnn_stage2 import PAGNNStage2

SEED = 42
TRAIN_FRAMES = 800
VAL_FRAMES = 300
TARGET_THRESHOLD = 0.91
AFFINITY_THRESHOLD = 0.40
MAX_OBJECT_DISTANCE = 35.0
OBJECT_K = 8
EPOCHS = 20
LR = 0.001

np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# Load the already-trained Stage 1 model.
ckpt = torch.load(
    "outputs/pagnn_stage1_v2_1000frames/best_model.pth",
    map_location=device,
    weights_only=False,
)
stage1 = PAGNNStage1(4, ckpt["hidden_dim"]).to(device)
stage1.load_state_dict(ckpt["model_state_dict"])
stage1.eval()

def make_object_graph(sample):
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

    src = edges[0].cpu().numpy()
    dst = edges[1].cpu().numpy()
    keep = predicted[src] & predicted[dst] & (
        affinity_prob >= AFFINITY_THRESHOLD
    )

    a = mapping[src[keep]]
    b = mapping[dst[keep]]
    n = len(indices)

    adjacency = coo_matrix(
        (np.ones(2 * len(a)),
         (np.concatenate([a, b]), np.concatenate([b, a]))),
        shape=(n, n),
    ).tocsr()

    _, cluster_ids = connected_components(
        adjacency, directed=False, return_labels=True
    )

    features = raw.cpu().numpy()
    object_features = []
    object_labels = []
    object_purities = []

    for cluster in np.unique(cluster_ids):
        members = indices[cluster_ids == cluster]
        pts = features[members]
        member_labels = labels[members]
        member_labels = member_labels[member_labels >= 0]

        if len(member_labels) == 0:
            continue

        counts = np.bincount(member_labels.astype(np.int64), minlength=3)
        label = int(np.argmax(counts))
        purity = float(counts[label] / counts.sum())

        # Object feature vector: 11 dimensions.
        x = pts[:, 0]
        y = pts[:, 1]
        vr = pts[:, 2]
        amp = np.log1p(np.maximum(pts[:, 3], 0))

        obj = [
            np.mean(x) / 80.0,
            np.mean(y) / 80.0,
            np.std(x) / 20.0,
            np.std(y) / 20.0,
            np.mean(vr) / 45.0,
            np.std(vr) / 20.0,
            np.mean(amp) / 20.0,
            np.std(amp) / 5.0,
            np.log1p(len(members)) / 5.0,
            (np.max(x) - np.min(x)) / 20.0,
            (np.max(y) - np.min(y)) / 20.0,
        ]

        object_features.append(obj)
        object_labels.append(label)
        object_purities.append(purity)

    if not object_features:
        return None

    # Discard highly mixed clusters during this first prototype.
    keep = np.asarray(object_purities) >= 0.60
    X = np.asarray(object_features, dtype=np.float32)[keep]
    Y = np.asarray(object_labels, dtype=np.int64)[keep]

    if len(X) == 0:
        return None

    # Spatial object graph: connect up to K nearest objects within 35 m.
    positions = X[:, :2] * 80.0
    velocities = X[:, 4] * 45.0
    edge_src, edge_dst, edge_features = [], [], []

    if len(X) > 1:
        distances = np.linalg.norm(
            positions[:, None, :] - positions[None, :, :], axis=2
        )

        for i in range(len(X)):
            neighbours = np.argsort(distances[i])
            neighbours = [
                j for j in neighbours
                if j != i and distances[i, j] <= MAX_OBJECT_DISTANCE
            ][:OBJECT_K]

            for j in neighbours:
                dx, dy = positions[j] - positions[i]
                dv = velocities[j] - velocities[i]
                edge_src.append(j)
                edge_dst.append(i)
                edge_features.append([
                    dx / MAX_OBJECT_DISTANCE,
                    dy / MAX_OBJECT_DISTANCE,
                    dv / 45.0,
                ])

    if edge_src:
        edge_index = torch.tensor(
            [edge_src, edge_dst], dtype=torch.long, device=device
        )
        edge_attr = torch.tensor(
            edge_features, dtype=torch.float32, device=device
        )
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
        edge_attr = torch.empty((0, 3), dtype=torch.float32, device=device)

    return (
        torch.tensor(X, dtype=torch.float32, device=device),
        torch.tensor(Y, dtype=torch.long, device=device),
        edge_index,
        edge_attr,
    )


def prepare_split(split, count, seed):
    ds = RadarGhostDataset(split=split)
    rng = np.random.default_rng(seed)
    indices = sorted(rng.choice(len(ds), min(count, len(ds)), replace=False))

    graphs = []
    for i, idx in enumerate(indices, 1):
        graph = make_object_graph(ds[idx])
        if graph is not None and len(graph[1]) > 0:
            graphs.append(graph)

        if i % 50 == 0:
            print(f"{split}: processed {i}/{len(indices)} frames")

    print(f"{split}: usable graphs={len(graphs)}")
    if graphs:
        all_labels = torch.cat([g[1] for g in graphs])
        print("Object class counts [background, real, ghost]:",
              torch.bincount(all_labels.cpu(), minlength=3).tolist())
    return graphs


train_graphs = prepare_split("train", TRAIN_FRAMES, SEED)
val_graphs = prepare_split("val", VAL_FRAMES, SEED + 1)

if not train_graphs or not val_graphs:
    raise RuntimeError("No usable train or validation object graphs.")

train_labels = torch.cat([g[1] for g in train_graphs])
counts = torch.bincount(train_labels, minlength=3).float()
weights = counts.sum() / (3.0 * counts.clamp(min=1))
weights = weights / weights.mean()
print("Class weights:", weights.tolist())

model = PAGNNStage2(input_dim=11, hidden_dim=64).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)

best_f1 = -1.0
best_epoch = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_losses = []

    order = np.random.permutation(len(train_graphs))
    for idx in order:
        X, Y, edge_index, edge_attr = train_graphs[idx]
        optimizer.zero_grad()
        logits = model(X, edge_index, edge_attr)
        loss = F.cross_entropy(logits, Y, weight=weights)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        train_losses.append(loss.item())

    model.eval()
    all_pred, all_true = [], []
    val_losses = []

    with torch.no_grad():
        for X, Y, edge_index, edge_attr in val_graphs:
            logits = model(X, edge_index, edge_attr)
            val_losses.append(
                F.cross_entropy(logits, Y, weight=weights).item()
            )
            all_pred.extend(logits.argmax(dim=1).cpu().numpy())
            all_true.extend(Y.cpu().numpy())

    p, r, f1, _ = precision_recall_fscore_support(
        all_true, all_pred, labels=[0, 1, 2],
        zero_division=0
    )
    macro = float(np.mean(f1))

    print(
        f"Epoch {epoch:02d}/{EPOCHS} "
        f"train_loss={np.mean(train_losses):.4f} "
        f"val_loss={np.mean(val_losses):.4f} "
        f"macro_F1={macro:.4f} "
        f"background_F1={f1[0]:.4f} "
        f"real_F1={f1[1]:.4f} "
        f"ghost_F1={f1[2]:.4f}"
    )

    if macro > best_f1:
        best_f1 = macro
        best_epoch = epoch
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_dim": 11,
                "hidden_dim": 64,
                "target_threshold": TARGET_THRESHOLD,
                "affinity_threshold": AFFINITY_THRESHOLD,
                "epoch": epoch,
                "macro_f1": macro,
                "class_f1": f1,
                "seed": SEED,
            },
            "outputs/pagnn_stage2_spatial_expanded_best.pth",
        )
        np.save(
            "outputs/pagnn_stage2_spatial_expanded_validation_confusion.npy",
            confusion_matrix(all_true, all_pred, labels=[0, 1, 2]),
        )

print("\n========== STAGE 2 SUMMARY ==========")
print("Best epoch:", best_epoch)
print("Best validation macro F1:", round(best_f1, 4))
print("Saved: outputs/pagnn_stage2_spatial_expanded_best.pth")
print("This is an object-level spatial graph prototype, not full physics-aware PAGNN.")
