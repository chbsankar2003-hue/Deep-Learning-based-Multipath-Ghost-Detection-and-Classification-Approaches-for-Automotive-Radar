from pathlib import Path
import csv
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import (
    PAGNNStage1,
    normalize_radar_features,
)


SEED = 42
MAX_TRAIN_FRAMES = 1000
EPOCHS = 30
BATCH_SIZE = 512
LR = 0.001

STAGE1_CHECKPOINT = (
    "outputs/pagnn_stage1_v2_1000frames/best_model.pth"
)

OUTPUT_DIR = Path("outputs/stage2_v1_1000frames")


class GhostClassifier(nn.Module):
    """Classify a Stage 1 target embedding as real or ghost."""

    def __init__(self, input_dim=64):
        super().__init__()

        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.network(x)


def extract_embeddings(dataset, stage1, split, max_frames=0):
    """Extract frozen Stage 1 embeddings for real and ghost points."""

    indices = list(range(len(dataset)))

    if max_frames > 0 and len(indices) > max_frames:
        rng = random.Random(SEED)
        indices = sorted(rng.sample(indices, max_frames))

    embeddings = []
    labels_out = []

    print(f"\nExtracting {split} embeddings from {len(indices)} frames")

    stage1.eval()

    with torch.no_grad():
        for position, index in enumerate(indices, start=1):
            sample = dataset[index]

            raw = torch.as_tensor(
                sample["features"],
                dtype=torch.float32
            )

            labels = np.asarray(
                sample["labels"]["target_label"]
            )

            target_mask = np.isin(labels, [1, 2])

            if not target_mask.any():
                continue

            edge_index, _ = build_radius_knn_graph(
                raw,
                k=16,
                radius=4.0
            )

            features = normalize_radar_features(raw)

            output = stage1(features, edge_index)

            point_embeddings = (
                output["point_embeddings"].cpu().numpy()
            )

            embeddings.append(
                point_embeddings[target_mask].astype(np.float32)
            )

            # Real = 0, Ghost = 1
            labels_out.append(
                (labels[target_mask] == 2).astype(np.int64)
            )

            if position % 100 == 0 or position == len(indices):
                print(
                    f"{split}: {position}/{len(indices)} frames processed"
                )

    if not embeddings:
        raise RuntimeError(f"No target embeddings extracted for {split}")

    X = np.concatenate(embeddings, axis=0)
    y = np.concatenate(labels_out, axis=0)

    print(f"{split} embeddings:", X.shape)
    print(f"{split} real:", int((y == 0).sum()))
    print(f"{split} ghost:", int((y == 1).sum()))

    return X, y


def calculate_metrics(probabilities, targets, threshold=0.5):
    predictions = probabilities >= threshold

    tp = int((predictions & (targets == 1)).sum())
    fp = int((predictions & (targets == 0)).sum())
    fn = int((~predictions & (targets == 1)).sum())
    tn = int((~predictions & (targets == 0)).sum())

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    ghost_f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    real_precision = tn / (tn + fn) if tn + fn else 0.0
    real_recall = tn / (tn + fp) if tn + fp else 0.0

    real_f1 = (
        2 * real_precision * real_recall /
        (real_precision + real_recall)
        if real_precision + real_recall else 0.0
    )

    return {
        "threshold": float(threshold),
        "ghost_precision": precision,
        "ghost_recall": recall,
        "ghost_f1": ghost_f1,
        "real_f1": real_f1,
        "macro_f1": (ghost_f1 + real_f1) / 2,
        "tp_ghost": tp,
        "fp_ghost": fp,
        "fn_ghost": fn,
        "tn_real": tn,
    }


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    device = torch.device("cpu")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", device)
    print("Loading Stage 1 V2 checkpoint...")

    checkpoint = torch.load(
        STAGE1_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    stage1 = PAGNNStage1(input_dim=4, hidden_dim=64)
    stage1.load_state_dict(checkpoint["model_state_dict"])
    stage1.eval()

    print("Stage 1 checkpoint epoch:", checkpoint["epoch"])

    train_dataset = RadarGhostDataset(split="train")
    val_dataset = RadarGhostDataset(split="val")

    X_train, y_train = extract_embeddings(
        train_dataset,
        stage1,
        "train",
        MAX_TRAIN_FRAMES
    )

    X_val, y_val = extract_embeddings(
        val_dataset,
        stage1,
        "validation",
        0
    )

    np.savez(
        OUTPUT_DIR / "stage2_embeddings.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val
    )

    print("\nEmbedding cache saved.")

    train_counts = np.bincount(y_train, minlength=2)

    if np.any(train_counts == 0):
        raise RuntimeError("Training data is missing a class.")

    class_weights = len(y_train) / (2.0 * train_counts)

    print("\nClass weights:")
    print("Real:", class_weights[0])
    print("Ghost:", class_weights[1])

    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train)

    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = GhostClassifier(input_dim=64).to(device)

    weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    )

    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    history = []

    print("\n========== STAGE 2 TRAINING ==========")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for xb, yb in train_loader:
            optimizer.zero_grad()

            logits = model(xb)
            loss = criterion(logits, yb)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(yb)
            seen += len(yb)

        model.eval()

        with torch.no_grad():
            val_logits = model(X_val_t)
            val_probabilities = torch.softmax(
                val_logits, dim=1
            )[:, 1].numpy()

        val_metrics = calculate_metrics(
            val_probabilities,
            y_val,
            threshold=0.5
        )

        train_loss = running_loss / max(seen, 1)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **val_metrics
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"loss={train_loss:.5f} | "
            f"ghost P={val_metrics['ghost_precision']:.4f} | "
            f"ghost R={val_metrics['ghost_recall']:.4f} | "
            f"ghost F1={val_metrics['ghost_f1']:.4f} | "
            f"macro F1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "class_weights": class_weights.tolist(),
                    "seed": SEED,
                    "stage1_checkpoint": STAGE1_CHECKPOINT,
                },
                OUTPUT_DIR / "best_model.pth"
            )

    with (OUTPUT_DIR / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(history[0].keys())
        )
        writer.writeheader()
        writer.writerows(history)

    print("\nBest epoch:", best_epoch)
    print("Best validation macro F1:", best_macro_f1)

    # Evaluate the selected checkpoint and tune the ghost threshold
    best_checkpoint = torch.load(
        OUTPUT_DIR / "best_model.pth",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        probabilities = torch.softmax(
            model(X_val_t), dim=1
        )[:, 1].numpy()

    np.save(
        OUTPUT_DIR / "validation_ghost_probabilities.npy",
        probabilities
    )

    np.save(
        OUTPUT_DIR / "validation_ghost_targets.npy",
        y_val
    )

    results = [
        calculate_metrics(probabilities, y_val, threshold)
        for threshold in np.arange(0.05, 0.96, 0.01)
    ]

    best = max(results, key=lambda x: x["ghost_f1"])

    with (OUTPUT_DIR / "threshold_results.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n========== FINAL VALIDATION RESULTS ==========")

    for threshold in [0.5, best["threshold"]]:
        result = calculate_metrics(
            probabilities, y_val, threshold
        )

        print(f"\nThreshold: {threshold:.2f}")

        for key, value in result.items():
            print(f"{key}: {value}")

    print("\nBest checkpoint:", OUTPUT_DIR / "best_model.pth")
    print("History:", OUTPUT_DIR / "history.csv")
    print("Threshold results:", OUTPUT_DIR / "threshold_results.csv")
    print("\nSTAGE 2 TRAINING COMPLETE")


if __name__ == "__main__":
    main()
