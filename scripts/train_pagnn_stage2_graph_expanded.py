import sys

import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features
from src.models.pagnn_stage2 import PAGNNStage2
from src.graph.object_graph import build_objects, EDGE_DIM

# usage: python -m scripts.train_pagnn_stage2_graph_expanded [seed] [physics|spatial]
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
PHYSICS = not (len(sys.argv) > 2 and sys.argv[2] == "spatial")
TAG = "physics" if PHYSICS else "spatial"
SENSOR = (3.624, 0.0)   # midpoint of left/right radar origins, validated residual 0.000 m
EXTRA_TOL = 1.0       # half the 1.316 m radar baseline plus margin
TRAIN_FRAMES = 3000
VAL_FRAMES = 1000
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

COVER = {0: [0, 0], 1: [0, 0], 2: [0, 0]}   # class -> [objects with a forward reflection edge, all objects]


def make_object_graph(sample):
    """Stage-1 inference -> clusters -> objects + spatial AND reflection edges (src/graph/object_graph.py)."""
    raw = sample["features"].to(device, dtype=torch.float32)
    with torch.no_grad():
        edges, _ = build_radius_knn_graph(raw, k=16, radius=4.0)
        out = stage1(normalize_radar_features(raw), edges)
        tp = torch.sigmoid(out["target_logits"]).cpu().numpy()
        ap = torch.sigmoid(out["affinity_logits"]).cpu().numpy()
    o = build_objects(
        raw.cpu().numpy(), sample["labels"]["target_label"].cpu().numpy(), edges.cpu().numpy(), tp, ap,
        TARGET_THRESHOLD, AFFINITY_THRESHOLD, min_purity=0.60, physics=PHYSICS, sensor=SENSOR, extra_tol=EXTRA_TOL,
    )
    if o is None:
        return None
    for y, f in zip(o["Y"], o["fwd_in"]):
        COVER[int(y)][0] += int(f > 0)
        COVER[int(y)][1] += 1
    return (
        torch.tensor(o["X"], device=device),
        torch.tensor(o["Y"], device=device),
        torch.tensor(o["edge_index"], device=device),
        torch.tensor(o["edge_attr"], device=device),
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

print("\nPHYSICS CHECK - share of objects receiving a FORWARD reflection edge (ghost should be >> real):")
for name, c in zip(["background", "real", "ghost"], [0, 1, 2]):
    k, n_ = COVER[c]
    print(f"  {name:10s} {k:5d}/{n_:5d} = {k / max(n_, 1):.3f}")

if not train_graphs or not val_graphs:
    raise RuntimeError("No usable train or validation object graphs.")

train_labels = torch.cat([g[1] for g in train_graphs])
counts = torch.bincount(train_labels, minlength=3).float()
weights = counts.sum() / (3.0 * counts.clamp(min=1))
weights = weights / weights.mean()
print("Class weights:", weights.tolist())

model = PAGNNStage2(input_dim=11, hidden_dim=64, edge_dim=EDGE_DIM).to(device)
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
                "edge_dim": EDGE_DIM,
                "physics": PHYSICS,
                "hidden_dim": 64,
                "target_threshold": TARGET_THRESHOLD,
                "affinity_threshold": AFFINITY_THRESHOLD,
                "epoch": epoch,
                "macro_f1": macro,
                "class_f1": f1,
                "seed": SEED,
            },
            f"outputs/pagnn_stage2_{TAG}_seed{SEED}_best.pth",
        )
        np.save(
            f"outputs/pagnn_stage2_{TAG}_seed{SEED}_val_confusion.npy",
            confusion_matrix(all_true, all_pred, labels=[0, 1, 2]),
        )

print("\n========== STAGE 2 SUMMARY ==========")
print("Best epoch:", best_epoch)
print("Best validation macro F1:", round(best_f1, 4))
print(f"Saved: outputs/pagnn_stage2_{TAG}_seed{SEED}_best.pth")
print("Mode:", TAG, "| object-level DEVELOPMENT metric (purity-filtered, same val used for epoch choice).")
