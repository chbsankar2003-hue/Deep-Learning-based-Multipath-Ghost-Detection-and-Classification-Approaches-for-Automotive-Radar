from pathlib import Path
import csv
import numpy as np
import torch

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features


def calculate_metrics(probabilities, targets, threshold):
    predictions = probabilities >= threshold

    tp = int(np.sum(predictions & targets))
    fp = int(np.sum(predictions & ~targets))
    fn = int(np.sum(~predictions & targets))
    tn = int(np.sum(~predictions & ~targets))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    checkpoint_path = Path("outputs/pagnn_stage1_v2_1000frames/best_model.pth")
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model = PAGNNStage1(input_dim=4, hidden_dim=64).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Loaded checkpoint epoch:", checkpoint["epoch"])
    print("Previous validation metrics:", checkpoint["val_metrics"])

    dataset = RadarGhostDataset(split="val")
    print("Validation frames:", len(dataset))

    all_probabilities = []
    all_targets = []
    skipped_frames = 0

    with torch.no_grad():
        for index in range(len(dataset)):
            sample = dataset[index]

            # Labels have already been decoded by the dataset.
            stage1_targets = torch.as_tensor(
                sample["labels"]["stage1_target"],
                dtype=torch.long,
                device=device
            )

            raw_features = torch.as_tensor(
                sample["features"],
                dtype=torch.float32,
                device=device
            )

            if len(raw_features) != len(stage1_targets):
                raise ValueError(
                    f"Point/label mismatch at frame {index}: "
                    f"{len(raw_features)} points versus "
                    f"{len(stage1_targets)} labels"
                )

            valid = stage1_targets >= 0

            if not valid.any():
                skipped_frames += 1
                continue

            # Build graph from physical coordinates before normalisation.
            edge_index, edge_attributes = build_radius_knn_graph(
                raw_features,
                k=16,
                radius=4.0
            )

            features = normalize_radar_features(raw_features)
            outputs = model(features, edge_index)

            probabilities = torch.sigmoid(
                outputs["target_logits"].reshape(-1)
            )

            all_probabilities.append(
                probabilities[valid].cpu().numpy()
            )

            all_targets.append(
                (stage1_targets[valid] == 1).cpu().numpy()
            )

            if (index + 1) % 250 == 0 or index + 1 == len(dataset):
                print(
                    f"Processed {index + 1}/{len(dataset)} frames"
                )

    if not all_probabilities:
        raise RuntimeError("No valid validation points were collected.")

    probabilities = np.concatenate(all_probabilities).astype(np.float64)
    targets = np.concatenate(all_targets).astype(bool)

    audit_dir = Path("outputs/pagnn_stage1_v2_1000frames")
    np.save(audit_dir / "validation_probabilities.npy", probabilities)
    np.save(audit_dir / "validation_targets.npy", targets)

    print("\\nSaved raw validation predictions:")
    print("  validation_probabilities.npy:", probabilities.shape)
    print("  validation_targets.npy:", targets.shape)

    print("\n========== VALIDATION DATA SUMMARY ==========")
    print("Valid radar points:", len(targets))
    print("Target points (real + ghost):", int(targets.sum()))
    print("Background points:", int((~targets).sum()))
    print("Skipped frames:", skipped_frames)
    print("Target percentage:", f"{100 * targets.mean():.6f}%")

    default_result = calculate_metrics(
        probabilities, targets, 0.50
    )

    print("\n========== GLOBAL METRICS AT THRESHOLD 0.50 ==========")
    for key, value in default_result.items():
        print(f"{key}: {value}")

    thresholds = np.arange(0.01, 1.00, 0.01)

    results = [
        calculate_metrics(probabilities, targets, threshold)
        for threshold in thresholds
    ]

    print("\n========== GLOBAL THRESHOLD COMPARISON ==========")
    print(
        f"{'Threshold':>10} {'Precision':>12} {'Recall':>12} "
        f"{'F1':>10} {'TP':>10} {'FP':>10} {'FN':>10}"
    )

    for result in results:
        print(
            f"{result['threshold']:10.2f} "
            f"{result['precision']:12.5f} "
            f"{result['recall']:12.5f} "
            f"{result['f1']:10.5f} "
            f"{result['tp']:10d} "
            f"{result['fp']:10d} "
            f"{result['fn']:10d}"
        )

    best = max(results, key=lambda result: result["f1"])

    print("\n========== BEST VALIDATION THRESHOLD ==========")
    for key, value in best.items():
        print(f"{key}: {value}")

    output_path = Path(
        "outputs/pagnn_stage1_v2_1000frames/global_target_threshold_results.csv"
    )

    with output_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    main()
