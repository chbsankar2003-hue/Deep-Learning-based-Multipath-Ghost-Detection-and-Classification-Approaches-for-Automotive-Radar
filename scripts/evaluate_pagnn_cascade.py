from pathlib import Path
import csv
import time

import numpy as np
import torch
import torch.nn as nn

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

STAGE1_CHECKPOINT = Path(
    "outputs/pagnn_stage1_v2_1000frames/best_model.pth"
)
STAGE2_CHECKPOINT = Path(
    "outputs/stage2_v1_1000frames/best_model.pth"
)

OUTPUT_DIR = Path("outputs/pagnn_cascade_v1")

STAGE1_THRESHOLD = 0.91
STAGE2_GHOST_THRESHOLD = 0.71

K = 16
RADIUS = 4.0
HIDDEN_DIM = 64


# ------------------------------------------------------------
# Stage 2 classifier (same architecture used during training)
# ------------------------------------------------------------

class GhostClassifier(nn.Module):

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


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

def class_metrics(confusion, class_index):

    tp = int(confusion[class_index, class_index])
    fp = int(confusion[:, class_index].sum() - tp)
    fn = int(confusion[class_index, :].sum() - tp)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": int(confusion[class_index, :].sum()),
    }


def print_metrics(name, confusion, class_names):

    total = int(confusion.sum())
    accuracy = (
        np.trace(confusion) / total if total else 0.0
    )

    print(f"\n========== {name} ==========")
    print("Rows = ground truth; columns = predictions")
    print("Class order:", class_names)
    print(confusion)
    print(f"Accuracy: {accuracy:.6f}")

    results = {}

    for index, class_name in enumerate(class_names):
        metrics = class_metrics(confusion, index)
        results[class_name] = metrics

        print(
            f"{class_name:12s} | "
            f"P={metrics['precision']:.4f} | "
            f"R={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f} | "
            f"N={metrics['support']}"
        )

    macro_f1 = np.mean(
        [results[name]["f1"] for name in class_names]
    )

    print(f"Macro F1: {macro_f1:.6f}")

    return results, accuracy, macro_f1


# ------------------------------------------------------------
# Main evaluation
# ------------------------------------------------------------

def main():

    torch.set_num_threads(2)
    device = torch.device("cpu")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", device)
    print("Stage 1 threshold:", STAGE1_THRESHOLD)
    print("Stage 2 ghost threshold:", STAGE2_GHOST_THRESHOLD)

    # Load Stage 1.
    print("\nLoading Stage 1 PAGNN V2...")

    checkpoint1 = torch.load(
        STAGE1_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    stage1 = PAGNNStage1(
        input_dim=4,
        hidden_dim=HIDDEN_DIM
    ).to(device)

    stage1.load_state_dict(
        checkpoint1["model_state_dict"]
    )
    stage1.eval()

    print("Stage 1 checkpoint epoch:", checkpoint1["epoch"])

    # Load Stage 2.
    print("\nLoading Stage 2 ghost classifier...")

    checkpoint2 = torch.load(
        STAGE2_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    stage2 = GhostClassifier(input_dim=HIDDEN_DIM).to(device)
    stage2.load_state_dict(
        checkpoint2["model_state_dict"]
    )
    stage2.eval()

    print("Stage 2 checkpoint epoch:", checkpoint2["epoch"])

    # Load full validation split.
    print("\nLoading full Radar Ghost validation split...")
    dataset = RadarGhostDataset(split="val")

    print("Validation frames:", len(dataset))

    # Confusion matrix class order:
    # 0 = background, 1 = real, 2 = ghost
    cascade_confusion = np.zeros((3, 3), dtype=np.int64)

    # Stage 1 binary confusion:
    # 0 = background, 1 = target
    stage1_confusion = np.zeros((2, 2), dtype=np.int64)

    all_true = []
    all_pred = []

    total_points = 0
    total_candidates = 0
    total_true_targets = 0

    total_stage1_time = 0.0
    total_stage2_time = 0.0
    total_pipeline_time = 0.0

    frame_records = []

    print("\n========== CASCADE VALIDATION ==========")

    with torch.inference_mode():

        for frame_index in range(len(dataset)):

            frame_start = time.perf_counter()

            sample = dataset[frame_index]

            raw_features = sample["features"].to(device)

            target_labels = (
                sample["labels"]["target_label"]
                .cpu()
                .numpy()
                .astype(np.int64)
            )

            valid_mask = target_labels >= 0

            if not valid_mask.any():
                continue

            # ---------------- Stage 1 ----------------

            stage1_start = time.perf_counter()

            edge_index, _ = build_radius_knn_graph(
                raw_features,
                k=K,
                radius=RADIUS
            )

            normalized_features = normalize_radar_features(
                raw_features
            )

            output1 = stage1(
                normalized_features,
                edge_index
            )

            target_probabilities = torch.sigmoid(
                output1["target_logits"]
            )

            candidate_mask = (
                target_probabilities >= STAGE1_THRESHOLD
            )

            candidate_indices = torch.where(
                candidate_mask
            )[0]

            stage1_time = time.perf_counter() - stage1_start

            # ---------------- Stage 2 ----------------

            stage2_start = time.perf_counter()

            predicted_classes = torch.zeros(
                len(target_labels),
                dtype=torch.long,
                device=device
            )

            if len(candidate_indices) > 0:

                candidate_embeddings = (
                    output1["point_embeddings"][candidate_indices]
                )

                ghost_logits = stage2(candidate_embeddings)

                ghost_probabilities = torch.softmax(
                    ghost_logits,
                    dim=1
                )[:, 1]

                predicted_ghost = (
                    ghost_probabilities >= STAGE2_GHOST_THRESHOLD
                )

                # Stage 2 output:
                # 0 = real
                # 1 = ghost
                predicted_classes[candidate_indices] = torch.where(
                    predicted_ghost,
                    torch.tensor(2, device=device),
                    torch.tensor(1, device=device)
                )

            stage2_time = time.perf_counter() - stage2_start

            # ---------------- Evaluation ----------------

            predictions = predicted_classes.cpu().numpy()

            # Evaluate only points with valid ground-truth labels.
            y_true = target_labels[valid_mask]
            y_pred = predictions[valid_mask]

            for true_class, predicted_class in zip(y_true, y_pred):
                cascade_confusion[
                    int(true_class),
                    int(predicted_class)
                ] += 1

            true_binary = (y_true > 0).astype(np.int64)
            pred_binary = (y_pred > 0).astype(np.int64)

            for true_class, predicted_class in zip(
                true_binary, pred_binary
            ):
                stage1_confusion[
                    int(true_class),
                    int(predicted_class)
                ] += 1

            all_true.append(y_true)
            all_pred.append(y_pred)

            valid_points = int(valid_mask.sum())
            candidates = int(candidate_mask.sum())
            true_targets = int((y_true > 0).sum())

            total_points += valid_points
            total_candidates += candidates
            total_true_targets += true_targets

            total_stage1_time += stage1_time
            total_stage2_time += stage2_time

            frame_time = time.perf_counter() - frame_start
            total_pipeline_time += frame_time

            frame_records.append({
                "frame_index": frame_index,
                "frame_id": sample["frame_id"],
                "valid_points": valid_points,
                "stage1_candidates": candidates,
                "ground_truth_targets": true_targets,
                "stage1_seconds": stage1_time,
                "stage2_seconds": stage2_time,
                "pipeline_seconds": frame_time,
            })

            if (
                (frame_index + 1) % 100 == 0
                or frame_index + 1 == len(dataset)
            ):
                print(
                    f"Processed {frame_index + 1}/{len(dataset)} frames | "
                    f"candidates={total_candidates}"
                )

    # ---------------- Final metrics ----------------

    if not all_true:
        raise RuntimeError("No valid validation points were evaluated.")

    print("\n\n========== RESULTS ==========")

    stage1_results, stage1_accuracy, stage1_macro_f1 = print_metrics(
        "STAGE 1 TARGET DETECTION",
        stage1_confusion,
        ["background", "target"]
    )

    cascade_results, cascade_accuracy, cascade_macro_f1 = print_metrics(
        "COMPLETE THREE-CLASS CASCADE",
        cascade_confusion,
        ["background", "real", "ghost"]
    )

    # ---------------- Timing and model information ----------------

    total_frames = len(frame_records)

    average_pipeline_ms = (
        1000.0 * total_pipeline_time / total_frames
        if total_frames else 0.0
    )

    average_stage1_ms = (
        1000.0 * total_stage1_time / total_frames
        if total_frames else 0.0
    )

    average_stage2_ms = (
        1000.0 * total_stage2_time / total_frames
        if total_frames else 0.0
    )

    stage1_parameters = sum(
        p.numel() for p in stage1.parameters()
    )
    stage2_parameters = sum(
        p.numel() for p in stage2.parameters()
    )

    stage1_size_mb = STAGE1_CHECKPOINT.stat().st_size / (1024 ** 2)
    stage2_size_mb = STAGE2_CHECKPOINT.stat().st_size / (1024 ** 2)

    print("\n========== PIPELINE SUMMARY ==========")
    print("Frames evaluated:", total_frames)
    print("Valid points evaluated:", total_points)
    print("Stage 1 candidates:", total_candidates)
    print("Ground-truth targets:", total_true_targets)

    print(
        "Candidate / valid-point percentage:",
        100.0 * total_candidates / max(total_points, 1)
    )

    print("\nTiming (CPU):")
    print(f"Average Stage 1: {average_stage1_ms:.3f} ms/frame")
    print(f"Average Stage 2: {average_stage2_ms:.3f} ms/frame")
    print(f"Average complete pipeline: {average_pipeline_ms:.3f} ms/frame")

    print("\nModel parameters:")
    print("Stage 1:", stage1_parameters)
    print("Stage 2:", stage2_parameters)
    print("Combined:", stage1_parameters + stage2_parameters)

    print("\nCheckpoint sizes:")
    print(f"Stage 1: {stage1_size_mb:.3f} MB")
    print(f"Stage 2: {stage2_size_mb:.3f} MB")
    print(f"Combined: {stage1_size_mb + stage2_size_mb:.3f} MB")

    # ---------------- Save outputs ----------------

    with (OUTPUT_DIR / "cascade_metrics.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.writer(f)
        writer.writerow(["metric", "value"])

        writer.writerow(["stage1_threshold", STAGE1_THRESHOLD])
        writer.writerow(["stage2_ghost_threshold", STAGE2_GHOST_THRESHOLD])

        writer.writerow(["stage1_accuracy", stage1_accuracy])
        writer.writerow(["stage1_macro_f1", stage1_macro_f1])

        writer.writerow(["cascade_accuracy", cascade_accuracy])
        writer.writerow(["cascade_macro_f1", cascade_macro_f1])

        for class_name, metrics in cascade_results.items():
            for metric_name, value in metrics.items():
                writer.writerow([
                    f"{class_name}_{metric_name}",
                    value
                ])

        writer.writerow(["frames_evaluated", total_frames])
        writer.writerow(["valid_points", total_points])
        writer.writerow(["stage1_candidates", total_candidates])
        writer.writerow(["ground_truth_targets", total_true_targets])

        writer.writerow(["average_stage1_ms_per_frame", average_stage1_ms])
        writer.writerow(["average_stage2_ms_per_frame", average_stage2_ms])
        writer.writerow(["average_pipeline_ms_per_frame", average_pipeline_ms])

        writer.writerow(["stage1_parameters", stage1_parameters])
        writer.writerow(["stage2_parameters", stage2_parameters])
        writer.writerow(["stage1_checkpoint_mb", stage1_size_mb])
        writer.writerow(["stage2_checkpoint_mb", stage2_size_mb])

    with (OUTPUT_DIR / "cascade_confusion_matrix.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.writer(f)
        writer.writerow(["true/predicted", "background", "real", "ghost"])

        for index, name in enumerate(["background", "real", "ghost"]):
            writer.writerow([name, *cascade_confusion[index].tolist()])

    with (OUTPUT_DIR / "frame_timings.csv").open(
        "w", newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(frame_records[0].keys())
        )
        writer.writeheader()
        writer.writerows(frame_records)

    np.save(OUTPUT_DIR / "cascade_confusion_matrix.npy", cascade_confusion)
    np.save(OUTPUT_DIR / "stage1_confusion_matrix.npy", stage1_confusion)

    print("\nSaved results to:", OUTPUT_DIR)
    print("  cascade_metrics.csv")
    print("  cascade_confusion_matrix.csv")
    print("  frame_timings.csv")
    print("  cascade_confusion_matrix.npy")
    print("  stage1_confusion_matrix.npy")
    print("\nCascade evaluation complete.")


if __name__ == "__main__":
    main()
