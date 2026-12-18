import csv
import json
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)

from src.models.pagnn_paper import PAGNNStage2

ROOT = Path("outputs/pagnn_paper_final")
CACHE = ROOT / "stage2_cache" / "test"
STAGE2 = ROOT / "stage2"
OUT = ROOT / "cluster_classification"
THRESHOLD = 0.5141
SENSOR = np.array([3.624, 0.0], dtype=np.float32)


def find_state_dict(obj):
    if isinstance(obj, dict):
        if obj and all(torch.is_tensor(v) for v in obj.values()):
            return obj
        for value in obj.values():
            found = find_state_dict(value)
            if found is not None:
                return found
    return None


def load_model():
    checkpoint = torch.load(
        STAGE2 / "best_model.pth",
        map_location="cpu",
        weights_only=False,
    )
    state = find_state_dict(checkpoint)
    if state is None:
        raise RuntimeError("Could not locate Stage 2 model weights.")

    model = PAGNNStage2(input_channels=8, hidden_channels=64)
    model.load_state_dict(state)
    model.eval()
    return model


def load_records():
    records = []
    for path in sorted(CACHE.glob("shard_*.pt")):
        records.extend(torch.load(path, map_location="cpu", weights_only=False))
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    print("Loading trained Stage 2 model, scaler and test graphs...")
    model = load_model()
    scaler = torch.load(
        STAGE2 / "feature_scaler.pt",
        map_location="cpu",
        weights_only=False,
    )
    mean, std = scaler["mean"].float(), scaler["std"].float()
    records = load_records()
    print(f"Test graph records loaded: {len(records):,}")

    rows = []
    frame_data = []
    all_y, all_p = [], []

    with torch.inference_mode():
        for record in records:
            X = record["X"].float()
            if len(X) == 0:
                continue

            x = (X - mean) / std
            output = model(
                x,
                record["spatial"].long(),
                record["reflection"].long(),
                record["consistency"].float(),
            )
            probabilities = torch.sigmoid(output["ghost_logits"]).numpy()
            predicted = (probabilities >= THRESHOLD).astype(np.int64)

            centres = record["centres"].numpy()
            truth = record["Y"].numpy()
            sequence = str(record["sequence"])
            frame_id = int(record["frame_id"])
            spatial = record["spatial"].numpy()
            reflection = record["reflection"].numpy()

            for i in range(len(X)):
                distance = float(np.linalg.norm(centres[i] - SENSOR))
                true_name = (
                    "REAL" if truth[i] == 0 else
                    "GHOST" if truth[i] == 1 else "UNKNOWN"
                )
                pred_name = "GHOST" if predicted[i] == 1 else "REAL"

                rows.append({
                    "sequence": sequence,
                    "frame_id": frame_id,
                    "cluster_id": i,
                    "centre_x_m": float(centres[i, 0]),
                    "centre_y_m": float(centres[i, 1]),
                    "range_m": distance,
                    "ghost_probability": float(probabilities[i]),
                    "predicted_class": pred_name,
                    "ground_truth_class": true_name,
                    "correct": (
                        bool(predicted[i] == truth[i])
                        if truth[i] in (0, 1) else ""
                    ),
                    "num_points_in_cluster": float(X[i, 5]),
                    "radius_m": float(X[i, 4]),
                    "nearest_reflector_distance_m": float(X[i, 6]),
                    "occlusion_feature": float(X[i, 7]),
                })

            valid = np.isin(truth, [0, 1])
            all_y.extend(truth[valid].tolist())
            all_p.extend(probabilities[valid].tolist())

            frame_data.append({
                "sequence": sequence,
                "frame_id": frame_id,
                "centres": centres,
                "probabilities": probabilities,
                "predicted": predicted,
                "truth": truth,
                "reflection": reflection,
                "spatial": spatial,
            })

    # Export every cluster prediction.
    csv_path = OUT / "test_cluster_predictions.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    y = np.asarray(all_y, dtype=np.int64)
    p = np.asarray(all_p, dtype=np.float64)
    pred = (p >= THRESHOLD).astype(np.int64)

    metrics = {
        "dataset": "Radar Ghost Dataset test split",
        "classification_unit": "Stage-1 predicted object cluster",
        "threshold": THRESHOLD,
        "threshold_selection": "Previously selected on validation data",
        "number_of_test_clusters_in_csv": len(rows),
        "number_of_labelled_clusters_evaluated": int(len(y)),
        "ghost_precision": float(precision_score(y, pred, zero_division=0)),
        "ghost_recall": float(recall_score(y, pred, zero_division=0)),
        "ghost_f1": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(
            y, pred, labels=[0, 1], average="macro", zero_division=0
        )),
        "accuracy": float(accuracy_score(y, pred)),
        "ghost_average_precision": float(average_precision_score(y, p)),
        "confusion_matrix_real_ghost": confusion_matrix(
            y, pred, labels=[0, 1]
        ).tolist(),
        "predicted_real_clusters": int((pred == 0).sum()),
        "predicted_ghost_clusters": int((pred == 1).sum()),
    }

    (OUT / "test_classification_summary.json").write_text(
        json.dumps(metrics, indent=2)
    )

    np.savez_compressed(
        OUT / "test_cluster_predictions.npz",
        y_true=y,
        ghost_probability=p,
        y_pred=pred,
        threshold=np.array(THRESHOLD),
    )

    # Select representative frames with the most reflection edges.
    candidates = sorted(
        frame_data,
        key=lambda d: (
            d["reflection"].shape[1],
            len(d["centres"]),
        ),
        reverse=True,
    )[:12]

    plot_dir = OUT / "frame_visualisations"
    plot_dir.mkdir(exist_ok=True)

    for number, frame in enumerate(candidates, start=1):
        centres = frame["centres"]
        probs = frame["probabilities"]
        predicted = frame["predicted"]
        truth = frame["truth"]
        reflection = frame["reflection"]

        fig, ax = plt.subplots(figsize=(10, 8))

        real_mask = predicted == 0
        ghost_mask = predicted == 1

        if real_mask.any():
            ax.scatter(
                centres[real_mask, 0], centres[real_mask, 1],
                marker="o", s=65, label="Predicted REAL",
            )
        if ghost_mask.any():
            ax.scatter(
                centres[ghost_mask, 0], centres[ghost_mask, 1],
                marker="X", s=85, label="Predicted GHOST",
            )

        # Draw hypothesised real-to-ghost reflection relationships.
        for src, dst in reflection.T:
            if src < len(centres) and dst < len(centres):
                a, b = centres[src], centres[dst]
                ax.plot(
                    [a[0], b[0]], [a[1], b[1]],
                    linestyle="--", linewidth=0.8, alpha=0.45,
                )

        ax.scatter(
            [SENSOR[0]], [SENSOR[1]],
            marker="*", s=180, label="Radar sensor",
        )

        for i, (xy, probability) in enumerate(zip(centres, probs)):
            ax.annotate(
                f"C{i}: {probability:.2f}",
                (xy[0], xy[1]),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
            )

        ax.set_title(
            f"{frame['sequence']} | frame {frame['frame_id']}\n"
            f"Predicted cluster classes; dashed lines = reflection edges"
        )
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.grid(True, alpha=0.25)
        ax.axis("equal")
        ax.legend()
        fig.tight_layout()

        filename = (
            f"{number:02d}_{frame['sequence']}_"
            f"frame_{frame['frame_id']}.png"
        )
        fig.savefig(plot_dir / filename, dpi=160)
        plt.close(fig)

    print("\n========== CLUSTER CLASSIFICATION RESULTS ==========")
    print(json.dumps(metrics, indent=2))
    print("\nSaved:")
    print(f"  CSV:       {csv_path}")
    print(f"  Summary:   {OUT / 'test_classification_summary.json'}")
    print(f"  NPZ:       {OUT / 'test_cluster_predictions.npz'}")
    print(f"  Plots:     {plot_dir}")
    print("\nNOTE: Plots show object-cluster centroids, not every original radar point.")


if __name__ == "__main__":
    main()
