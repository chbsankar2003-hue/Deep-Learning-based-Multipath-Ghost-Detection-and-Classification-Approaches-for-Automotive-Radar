from pathlib import Path
import csv
import time

import numpy as np
import torch
import torch.nn as nn

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features


S1_PATH = Path(
    "outputs/pagnn_stage1_v2_1000frames/best_model.pth"
)
S2_PATH = Path(
    "outputs/stage2_v2_three_class/best_model.pth"
)
OUT = Path("outputs/pagnn_cascade_v2")

S1_THRESHOLD = 0.91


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


def calculate_metrics(cm):

    results = []

    for c in range(3):

        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        fn = int(cm[c, :].sum() - tp)

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        results.append((precision, recall, f1))

    return results


def main():

    torch.set_num_threads(2)
    device = torch.device("cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    checkpoint1 = torch.load(
        S1_PATH,
        map_location=device,
        weights_only=False
    )

    stage1 = PAGNNStage1(input_dim=4, hidden_dim=64)
    stage1.load_state_dict(checkpoint1["model_state_dict"])
    stage1.eval()

    checkpoint2 = torch.load(
        S2_PATH,
        map_location=device,
        weights_only=False
    )

    stage2 = ThreeClassClassifier()
    stage2.load_state_dict(checkpoint2["model_state_dict"])
    stage2.eval()

    print("Stage 1 epoch:", checkpoint1["epoch"])
    print("Stage 2 epoch:", checkpoint2["epoch"])
    print("Stage 1 threshold:", S1_THRESHOLD)

    dataset = RadarGhostDataset(split="val")

    # Rows: true class. Columns: predicted class.
    # 0 = background, 1 = real, 2 = ghost.
    cm = np.zeros((3, 3), dtype=np.int64)

    total_points = 0
    total_candidates = 0
    total_stage1_seconds = 0.0
    total_stage2_seconds = 0.0
    total_pipeline_seconds = 0.0

    frame_times = []

    print("\n========== THREE-CLASS CASCADE EVALUATION ==========")

    with torch.inference_mode():

        for index in range(len(dataset)):

            frame_start = time.perf_counter()

            sample = dataset[index]
            raw = sample["features"].float()

            y = (
                sample["labels"]["target_label"]
                .cpu()
                .numpy()
                .astype(np.int64)
            )

            valid = y >= 0

            if not valid.any():
                continue

            # Stage 1
            t1 = time.perf_counter()

            edge_index, _ = build_radius_knn_graph(
                raw,
                k=16,
                radius=4.0
            )

            features = normalize_radar_features(raw)

            out1 = stage1(features, edge_index)

            probabilities = torch.sigmoid(
                out1["target_logits"]
            )

            candidate_mask = probabilities >= S1_THRESHOLD
            candidate_indices = torch.where(candidate_mask)[0]

            stage1_seconds = time.perf_counter() - t1

            # All points default to background.
            predictions = torch.zeros(
                len(y),
                dtype=torch.long
            )

            # Stage 2: classify candidate points into 0, 1, or 2.
            t2 = time.perf_counter()

            if len(candidate_indices):

                embeddings = out1["point_embeddings"][candidate_indices]

                logits = stage2(embeddings)

                candidate_predictions = logits.argmax(dim=1).cpu()

                predictions[candidate_indices.cpu()] = candidate_predictions

            stage2_seconds = time.perf_counter() - t2

            y_pred = predictions.numpy()

            # Evaluate valid labels only.
            np.add.at(
                cm,
                (y[valid], y_pred[valid]),
                1
            )

            valid_count = int(valid.sum())
            candidate_count = int(
                (candidate_mask.cpu().numpy() & valid).sum()
            )

            total_points += valid_count
            total_candidates += candidate_count

            total_stage1_seconds += stage1_seconds
            total_stage2_seconds += stage2_seconds

            pipeline_seconds = time.perf_counter() - frame_start
            total_pipeline_seconds += pipeline_seconds

            frame_times.append({
                "frame_id": sample["frame_id"],
                "valid_points": valid_count,
                "valid_candidates": candidate_count,
                "stage1_seconds": stage1_seconds,
                "stage2_seconds": stage2_seconds,
                "pipeline_seconds": pipeline_seconds,
            })

            if (index + 1) % 100 == 0 or index + 1 == len(dataset):
                print(
                    f"{index + 1}/{len(dataset)} frames | "
                    f"candidates={total_candidates}"
                )

    results = calculate_metrics(cm)
    class_names = ["background", "real", "ghost"]

    print("\n========== COMPLETE CASCADE RESULTS ==========")
    print("Rows = ground truth; columns = predictions")
    print("Class order:", class_names)
    print(cm)

    total = cm.sum()
    accuracy = np.trace(cm) / total if total else 0.0
    macro_f1 = np.mean([r[2] for r in results])

    print(f"\nAccuracy: {accuracy:.6f}")

    for name, (precision, recall, f1) in zip(
        class_names, results
    ):
        print(
            f"{name:12s} | "
            f"Precision={precision:.4f} | "
            f"Recall={recall:.4f} | "
            f"F1={f1:.4f}"
        )

    print(f"\nMacro F1: {macro_f1:.6f}")

    frames = len(frame_times)

    avg_s1 = 1000 * total_stage1_seconds / max(frames, 1)
    avg_s2 = 1000 * total_stage2_seconds / max(frames, 1)
    avg_total = 1000 * total_pipeline_seconds / max(frames, 1)

    print("\n========== TIMING ==========")
    print("Frames:", frames)
    print("Valid points:", total_points)
    print("Stage 1 candidates:", total_candidates)
    print(f"Average Stage 1: {avg_s1:.3f} ms/frame")
    print(f"Average Stage 2: {avg_s2:.3f} ms/frame")
    print(f"Average pipeline: {avg_total:.3f} ms/frame")

    with (OUT / "metrics.csv").open("w", newline="") as f:

        writer = csv.writer(f)
        writer.writerow(["metric", "value"])

        writer.writerow(["stage1_threshold", S1_THRESHOLD])
        writer.writerow(["accuracy", accuracy])
        writer.writerow(["macro_f1", macro_f1])

        for name, values in zip(class_names, results):
            writer.writerow([f"{name}_precision", values[0]])
            writer.writerow([f"{name}_recall", values[1]])
            writer.writerow([f"{name}_f1", values[2]])

        writer.writerow(["frames", frames])
        writer.writerow(["valid_points", total_points])
        writer.writerow(["stage1_candidates", total_candidates])
        writer.writerow(["average_stage1_ms", avg_s1])
        writer.writerow(["average_stage2_ms", avg_s2])
        writer.writerow(["average_pipeline_ms", avg_total])

    with (OUT / "confusion_matrix.csv").open("w", newline="") as f:

        writer = csv.writer(f)
        writer.writerow(["true/predicted", *class_names])

        for name, row in zip(class_names, cm):
            writer.writerow([name, *row.tolist()])

    with (OUT / "frame_timings.csv").open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(frame_times[0].keys())
        )
        writer.writeheader()
        writer.writerows(frame_times)

    np.save(OUT / "confusion_matrix.npy", cm)

    print("\nSaved results to:", OUT)
    print("Evaluation complete.")


if __name__ == "__main__":
    main()
