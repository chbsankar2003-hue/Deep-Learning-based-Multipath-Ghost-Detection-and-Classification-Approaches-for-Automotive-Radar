from pathlib import Path
import csv
import numpy as np
import torch
import torch.nn as nn

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.graph.graph_builder import build_radius_knn_graph
from src.models.pagnn_stage1 import PAGNNStage1, normalize_radar_features

S1_PATH = Path("outputs/pagnn_stage1_v2_1000frames/best_model.pth")
S2_PATH = Path("outputs/stage2_v1_1000frames/best_model.pth")
OUT = Path("outputs/pagnn_cascade_v1")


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


def calculate_metrics(cm):
    f1 = []

    for c in range(3):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        score = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )
        f1.append(score)

    ghost_precision = (
        cm[2, 2] / cm[:, 2].sum() if cm[:, 2].sum() else 0
    )
    ghost_recall = (
        cm[2, 2] / cm[2, :].sum() if cm[2, :].sum() else 0
    )

    return (
        ghost_precision,
        ghost_recall,
        f1[2],
        f1[1],
        float(np.mean(f1)),
    )


def main():
    torch.set_num_threads(2)
    device = torch.device("cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    print("Loading trained models...")

    c1 = torch.load(S1_PATH, map_location=device, weights_only=False)
    stage1 = PAGNNStage1(input_dim=4, hidden_dim=64)
    stage1.load_state_dict(c1["model_state_dict"])
    stage1.eval()

    c2 = torch.load(S2_PATH, map_location=device, weights_only=False)
    stage2 = GhostClassifier(64)
    stage2.load_state_dict(c2["model_state_dict"])
    stage2.eval()

    dataset = RadarGhostDataset(split="val")

    p1_all = []
    p2_all = []
    y_all = []

    print("\nExtracting validation probabilities...")

    with torch.inference_mode():
        for i in range(len(dataset)):
            sample = dataset[i]

            raw = sample["features"]
            labels = (
                sample["labels"]["target_label"]
                .numpy()
                .astype(np.int64)
            )

            valid = labels >= 0

            if not valid.any():
                continue

            edges, _ = build_radius_knn_graph(
                raw, k=16, radius=4.0
            )

            output1 = stage1(
                normalize_radar_features(raw), edges
            )

            p1 = torch.sigmoid(output1["target_logits"])

            # Compute Stage 2 probabilities once per point.
            # They are only used when Stage 1 selects a candidate.
            p2 = torch.softmax(
                stage2(output1["point_embeddings"]), dim=1
            )[:, 1]

            p1_all.append(p1.numpy()[valid])
            p2_all.append(p2.numpy()[valid])
            y_all.append(labels[valid])

            if (i + 1) % 200 == 0 or i + 1 == len(dataset):
                print(f"{i + 1}/{len(dataset)} frames")

    p1 = np.concatenate(p1_all)
    p2 = np.concatenate(p2_all)
    y = np.concatenate(y_all)

    print("\nValid points:", len(y))
    print(
        "Ground truth [background, real, ghost]:",
        np.bincount(y, minlength=3)
    )

    # Joint threshold search on validation only.
    s1_thresholds = sorted(
        set(np.round(
            np.append(np.arange(0.80, 0.991, 0.02), 0.91), 3
        ))
    )

    s2_thresholds = sorted(
        set(np.round(
            np.append(np.arange(0.30, 0.951, 0.05), 0.71), 3
        ))
    )

    results = []

    print("\nSearching threshold combinations...")

    for t1 in s1_thresholds:
        candidates = p1 >= t1

        for t2 in s2_thresholds:
            predictions = np.zeros(len(y), dtype=np.int64)

            predictions[candidates] = np.where(
                p2[candidates] >= t2, 2, 1
            )

            cm = np.bincount(
                3 * y + predictions, minlength=9
            ).reshape(3, 3)

            gp, gr, gf, real_f1, macro_f1 = calculate_metrics(cm)

            results.append({
                "stage1_threshold": float(t1),
                "stage2_threshold": float(t2),
                "ghost_precision": gp,
                "ghost_recall": gr,
                "ghost_f1": gf,
                "real_f1": real_f1,
                "macro_f1": macro_f1,
                "candidate_points": int(candidates.sum()),
                "confusion_matrix": cm,
            })

    output_csv = OUT / "joint_threshold_sweep.csv"

    with output_csv.open("w", newline="") as f:
        fields = [
            "stage1_threshold",
            "stage2_threshold",
            "ghost_precision",
            "ghost_recall",
            "ghost_f1",
            "real_f1",
            "macro_f1",
            "candidate_points",
        ]

        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in results:
            writer.writerow({k: row[k] for k in fields})

    best_ghost = max(
        results,
        key=lambda r: (r["ghost_f1"], r["ghost_precision"])
    )

    best_macro = max(
        results, key=lambda r: r["macro_f1"]
    )

    original = next(
        r for r in results
        if r["stage1_threshold"] == 0.91
        and r["stage2_threshold"] == 0.71
    )

    for title, row in [
        ("ORIGINAL THRESHOLDS", original),
        ("BEST GHOST F1", best_ghost),
        ("BEST THREE-CLASS MACRO F1", best_macro),
    ]:
        print(f"\n========== {title} ==========")
        print("Stage 1 threshold:", row["stage1_threshold"])
        print("Stage 2 threshold:", row["stage2_threshold"])
        print(f"Ghost precision: {row['ghost_precision']:.4f}")
        print(f"Ghost recall:    {row['ghost_recall']:.4f}")
        print(f"Ghost F1:        {row['ghost_f1']:.4f}")
        print(f"Real F1:         {row['real_f1']:.4f}")
        print(f"Macro F1:        {row['macro_f1']:.4f}")
        print("Candidate points:", row["candidate_points"])
        print("Confusion matrix:")
        print(row["confusion_matrix"])

    print("\nSaved:", output_csv)
    print("Threshold tuning complete.")


if __name__ == "__main__":
    main()
