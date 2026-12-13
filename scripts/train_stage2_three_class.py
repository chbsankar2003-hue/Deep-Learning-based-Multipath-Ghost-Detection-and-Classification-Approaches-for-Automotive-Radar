from pathlib import Path
import csv
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features


SEED = 42
MAX_TRAIN_FRAMES = 1000
EPOCHS = 30
BATCH_SIZE = 512
LR = 0.001

STAGE1_THRESHOLD = 0.91
STAGE1_CHECKPOINT = Path(
    "outputs/pagnn_stage1_v2_1000frames/best_model.pth"
)
OUTPUT_DIR = Path("outputs/stage2_v2_three_class")


class ThreeClassClassifier(nn.Module):

    def __init__(self, input_dim=64):
        super().__init__()

        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.network(x)


def extract_candidates(dataset, stage1, split, max_frames=0):

    indices = list(range(len(dataset)))

    if max_frames > 0 and len(indices) > max_frames:
        rng = random.Random(SEED)
        indices = sorted(rng.sample(indices, max_frames))

    embeddings = []
    labels_out = []

    counts = np.zeros(3, dtype=np.int64)
    total_candidates = 0

    print(
        f"\nExtracting {split} candidates from "
        f"{len(indices)} frames..."
    )

    stage1.eval()

    with torch.inference_mode():

        for position, index in enumerate(indices, start=1):

            sample = dataset[index]

            raw = sample["features"].float()

            labels = (
                sample["labels"]["target_label"]
                .cpu()
                .numpy()
                .astype(np.int64)
            )

            valid = labels >= 0

            if not valid.any():
                continue

            edge_index, _ = build_radius_knn_graph(
                raw,
                k=16,
                radius=4.0
            )

            features = normalize_radar_features(raw)

            output = stage1(features, edge_index)

            probabilities = torch.sigmoid(
                output["target_logits"]
            )

            candidate_mask = (
                probabilities >= STAGE1_THRESHOLD
            ).cpu().numpy()

            # Keep Stage-1 candidates with valid ground truth.
            selected = candidate_mask & valid

            if selected.any():

                point_embeddings = (
                    output["point_embeddings"].cpu().numpy()
                )

                selected_labels = labels[selected]

                embeddings.append(
                    point_embeddings[selected].astype(np.float32)
                )

                labels_out.append(selected_labels)

                counts += np.bincount(
                    selected_labels,
                    minlength=3
                )[:3]

                total_candidates += int(selected.sum())

            if (
                position % 100 == 0
                or position == len(indices)
            ):
                print(
                    f"{split}: {position}/{len(indices)} frames | "
                    f"candidates={total_candidates}"
                )

    if not embeddings:
        raise RuntimeError(f"No candidates extracted for {split}")

    X = np.concatenate(embeddings, axis=0)
    y = np.concatenate(labels_out, axis=0)

    print(f"\n{split} candidate embeddings:", X.shape)
    print("Background candidates:", int(counts[0]))
    print("Real candidates:", int(counts[1]))
    print("Ghost candidates:", int(counts[2]))

    return X, y


def metrics(y_true, y_pred):

    cm = np.zeros((3, 3), dtype=np.int64)

    np.add.at(cm, (y_true, y_pred), 1)

    class_f1 = []

    for c in range(3):

        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        class_f1.append(f1)

    return cm, class_f1, float(np.mean(class_f1))


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)

    device = torch.device("cpu")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", device)
    print("Stage 1 candidate threshold:", STAGE1_THRESHOLD)

    checkpoint = torch.load(
        STAGE1_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    stage1 = PAGNNStage1(input_dim=4, hidden_dim=64)
    stage1.load_state_dict(checkpoint["model_state_dict"])
    stage1.eval()

    print("Loaded Stage 1 checkpoint epoch:", checkpoint["epoch"])

    train_dataset = RadarGhostDataset(split="train")
    val_dataset = RadarGhostDataset(split="val")

    X_train, y_train = extract_candidates(
        train_dataset,
        stage1,
        "train",
        MAX_TRAIN_FRAMES
    )

    X_val, y_val = extract_candidates(
        val_dataset,
        stage1,
        "validation",
        0
    )

    np.savez_compressed(
        OUTPUT_DIR / "candidate_embeddings.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val
    )

    train_counts = np.bincount(y_train, minlength=3)

    if np.any(train_counts == 0):
        raise RuntimeError(
            f"Training candidates are missing a class: {train_counts}"
        )

    # Moderated inverse-frequency weights.
    # Square root avoids excessively weighting rare background candidates.
    class_weights = np.sqrt(
        len(y_train) / (3.0 * train_counts)
    )
    class_weights = class_weights / class_weights.mean()

    print("\nClass weights:")
    for name, weight in zip(
        ["background", "real", "ghost"],
        class_weights
    ):
        print(f"{name}: {weight:.4f}")

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train)
        ),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    X_val_t = torch.from_numpy(X_val)

    model = ThreeClassClassifier().to(device)

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(
            class_weights,
            dtype=torch.float32
        )
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    best_macro_f1 = -1.0
    best_epoch = 0
    history = []

    print("\n========== THREE-CLASS STAGE 2 TRAINING ==========")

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

        with torch.inference_mode():
            val_logits = model(X_val_t)
            val_predictions = val_logits.argmax(dim=1).numpy()

        cm, class_f1, macro_f1 = metrics(
            y_val,
            val_predictions
        )

        train_loss = running_loss / max(seen, 1)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "background_f1": class_f1[0],
            "real_f1": class_f1[1],
            "ghost_f1": class_f1[2],
            "macro_f1": macro_f1,
        }

        history.append(record)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"loss={train_loss:.5f} | "
            f"background F1={class_f1[0]:.4f} | "
            f"real F1={class_f1[1]:.4f} | "
            f"ghost F1={class_f1[2]:.4f} | "
            f"macro F1={macro_f1:.4f}"
        )

        if macro_f1 > best_macro_f1:

            best_macro_f1 = macro_f1
            best_epoch = epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_macro_f1": macro_f1,
                    "val_class_f1": class_f1,
                    "class_weights": class_weights.tolist(),
                    "seed": SEED,
                    "stage1_checkpoint": str(STAGE1_CHECKPOINT),
                    "stage1_threshold": STAGE1_THRESHOLD,
                    "class_names": [
                        "background",
                        "real",
                        "ghost"
                    ],
                },
                OUTPUT_DIR / "best_model.pth"
            )

    with (OUTPUT_DIR / "history.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(history[0].keys())
        )
        writer.writeheader()
        writer.writerows(history)

    # Evaluate the selected checkpoint on validation candidates.
    best = torch.load(
        OUTPUT_DIR / "best_model.pth",
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(best["model_state_dict"])
    model.eval()

    with torch.inference_mode():
        logits = model(X_val_t)
        probabilities = torch.softmax(logits, dim=1).numpy()
        predictions = probabilities.argmax(axis=1)

    cm, class_f1, macro_f1 = metrics(y_val, predictions)

    np.save(
        OUTPUT_DIR / "validation_probabilities.npy",
        probabilities
    )
    np.save(
        OUTPUT_DIR / "validation_targets.npy",
        y_val
    )

    print("\n========== BEST THREE-CLASS STAGE 2 ==========")
    print("Best epoch:", best_epoch)
    print("Best validation candidate macro F1:", macro_f1)
    print("Confusion matrix (rows=true, columns=predicted):")
    print(cm)

    for name, score in zip(
        ["background", "real", "ghost"],
        class_f1
    ):
        print(f"{name} F1: {score:.6f}")

    print("\nSaved checkpoint:", OUTPUT_DIR / "best_model.pth")
    print("Saved history:", OUTPUT_DIR / "history.csv")
    print("Training complete.")


if __name__ == "__main__":
    main()
