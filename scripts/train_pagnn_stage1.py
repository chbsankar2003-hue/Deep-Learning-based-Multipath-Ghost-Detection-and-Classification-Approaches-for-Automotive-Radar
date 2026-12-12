import argparse
import random
from pathlib import Path

import numpy as np
import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import (
    PAGNNStage1,
    normalize_radar_features,
    pagnn_stage1_loss
)


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_f1(logits, targets, valid):

    if valid.sum() == 0:
        return 0.0

    predictions = torch.sigmoid(logits[valid]) >= 0.5
    actual = targets[valid].bool()

    tp = (predictions & actual).sum().item()
    fp = (predictions & ~actual).sum().item()
    fn = (~predictions & actual).sum().item()

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    return 2 * precision * recall / max(precision + recall, 1e-12)


def process_frame(sample, model, device):

    raw_features = sample["features"].to(
        device,
        dtype=torch.float32
    )

    # Construct spatial neighbours using physical x/y coordinates in metres.
    edge_index, edge_attributes = build_radius_knn_graph(
        raw_features,
        k=16,
        radius=4.0
    )

    # Normalize features only after constructing the physical-space graph.
    features = normalize_radar_features(raw_features)

    stage1_targets = sample["labels"]["stage1_target"].to(
        device
    )

    instance_ids = sample["instance_ids"].to(
        device
    )

    outputs = model(
        features,
        edge_index
    )

    losses = pagnn_stage1_loss(
        outputs,
        stage1_targets,
        instance_ids,
        edge_index
    )

    return outputs, losses, stage1_targets, instance_ids, edge_index


def run_epoch(
    dataset,
    model,
    optimizer,
    device,
    training,
    max_frames=0
):

    model.train(training)

    total_loss = 0.0
    total_target_loss = 0.0
    total_affinity_loss = 0.0

    target_f1_values = []
    affinity_f1_values = []

    count = len(dataset)

    if max_frames > 0:
        count = min(count, max_frames)

    # Randomly sample across the COMPLETE training split.
    # This avoids using only the first sequences in sorted filename order.
    if training:
        # Draw a fresh subset across the complete training split each epoch.
        indices = random.sample(range(len(dataset)), count)
    elif max_frames > 0:
        # Use the same randomly selected validation subset every epoch.
        indices = random.Random(2026).sample(range(len(dataset)), count)
    else:
        # Evaluate every validation frame when max_frames is zero.
        indices = list(range(count))

    for step, index in enumerate(indices):

        sample = dataset[index]

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):

            outputs, losses, targets, instance_ids, edge_index = (
                process_frame(sample, model, device)
            )

            if training:
                losses["total_loss"].backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()

        target_valid = targets >= 0

        target_f1_values.append(
            calculate_f1(
                outputs["target_logits"].detach(),
                targets == 1,
                target_valid
            )
        )

        if edge_index.shape[1] > 0:

            src = edge_index[0]
            dst = edge_index[1]

            valid = (
                (targets[src] == 1)
                & (targets[dst] == 1)
                & (instance_ids[src] > 0)
                & (instance_ids[dst] > 0)
            )

            affinity_targets = (
                instance_ids[src] == instance_ids[dst]
            )

            affinity_f1_values.append(
                calculate_f1(
                    outputs["affinity_logits"].detach(),
                    affinity_targets,
                    valid
                )
            )

        total_loss += losses["total_loss"].item()
        total_target_loss += losses["target_loss"].item()
        total_affinity_loss += losses["affinity_loss"].item()

        if (step + 1) % 500 == 0:
            print(
                f"  Frames {step + 1}/{count} | "
                f"Loss {total_loss / (step + 1):.4f}"
            )

    denominator = max(count, 1)

    return {
        "loss": total_loss / denominator,
        "target_loss": total_target_loss / denominator,
        "affinity_loss": total_affinity_loss / denominator,
        "target_f1": float(np.mean(target_f1_values)),
        "affinity_f1": (
            float(np.mean(affinity_f1_values))
            if affinity_f1_values else 0.0
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--max-train-frames",
        type=int,
        default=0,
        help="0 means use all training frames"
    )

    parser.add_argument(
        "--max-val-frames",
        type=int,
        default=0,
        help="0 means use all validation frames"
    )

    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    train_dataset = RadarGhostDataset(split="train")
    val_dataset = RadarGhostDataset(split="val")

    model = PAGNNStage1(
        input_dim=4,
        hidden_dim=64
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )

    output_dir = Path("outputs/pagnn_stage1")
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    print("\nPAGNN STAGE 1 TRAINING")
    print("Train frames:", len(train_dataset))
    print("Validation frames:", len(val_dataset))
    print("Epochs:", args.epochs)

    for epoch in range(1, args.epochs + 1):

        print(f"\n========== EPOCH {epoch}/{args.epochs} ==========")

        train_metrics = run_epoch(
            train_dataset,
            model,
            optimizer,
            device,
            training=True,
            max_frames=args.max_train_frames
        )

        with torch.no_grad():

            val_metrics = run_epoch(
                val_dataset,
                model,
                optimizer,
                device,
                training=False,
                max_frames=args.max_val_frames
            )

        print("\nTRAIN")
        for key, value in train_metrics.items():
            print(f"{key}: {value:.5f}")

        print("\nVALIDATION")
        for key, value in val_metrics.items():
            print(f"{key}: {value:.5f}")

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "seed": args.seed,
            "learning_rate": args.learning_rate,
            "hidden_dim": 64,
            "k": 16,
            "radius": 4.0
        }

        torch.save(
            checkpoint,
            output_dir / f"checkpoint_epoch_{epoch:02d}.pth"
        )

        if val_metrics["loss"] < best_val_loss:

            best_val_loss = val_metrics["loss"]

            torch.save(
                checkpoint,
                output_dir / "best_model.pth"
            )

            print("\nNew best validation checkpoint saved.")

    print("\nSTAGE 1 TRAINING COMPLETED.")
    print("Best validation loss:", best_val_loss)
    print("Output directory:", output_dir)


if __name__ == "__main__":
    main()
