#!/usr/bin/env python3
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
)

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.models.pagnn_paper import PAGNNStage1
from src.graph.graph_builder import build_radius_knn_graph

ROOT = Path("outputs/pagnn_paper_final")
STAGE1_CKPT = ROOT / "stage1" / "best_model.pth"
STAGE2_DIR = ROOT / "stage2"
DEVICE = torch.device("cpu")
SENSOR = (3.624, 0.0)


def metrics(y, p, threshold):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= threshold).astype(np.int64)
    return {
        "count": int(len(y)),
        "real_count": int((y == 0).sum()),
        "ghost_count": int((y == 1).sum()),
        "threshold": float(threshold),
        "precision_ghost": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall_ghost": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "f1_ghost": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)) if len(y) else None,
        "confusion_matrix_real_ghost": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "average_precision_ghost": (
            float(average_precision_score(y, p))
            if len(np.unique(y)) == 2 else None
        ),
    }


def select_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    best = np.flatnonzero(f1 == np.nanmax(f1))
    # If tied, choose the highest threshold to favour precision.
    return float(thresholds[best[-1]])


def range_report(y, p, ranges, threshold):
    bins = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, np.inf)]
    result = {}
    for lo, hi in bins:
        mask = (ranges >= lo) & (ranges < hi)
        key = f"{lo}-{hi if np.isfinite(hi) else 'inf'}m"
        if mask.any():
            result[key] = metrics(y[mask], p[mask], threshold)
        else:
            result[key] = {"count": 0, "real_count": 0, "ghost_count": 0}
    return result


def analyse_stage2():
    val = np.load(STAGE2_DIR / "val_predictions.npz")
    test = np.load(STAGE2_DIR / "test_predictions.npz")

    vy, vp = val["labels"], val["probabilities"]
    ty, tp = test["labels"], test["probabilities"]
    tr = test["ranges"]

    threshold = select_threshold(vy, vp)
    result = {
        "description": (
            "Stage 2 object-cluster evaluation. Threshold selected by "
            "maximising validation ghost F1; test set is not used for selection."
        ),
        "validation": metrics(vy, vp, threshold),
        "test": metrics(ty, tp, threshold),
        "test_at_original_threshold_0_5": metrics(ty, tp, 0.5),
        "test_range_metrics": range_report(ty, tp, tr, threshold),
        "validation_selected_threshold": threshold,
    }

    (STAGE2_DIR / "final_threshold_analysis.json").write_text(
        json.dumps(result, indent=2)
    )
    print("\n========== STAGE 2 FINAL ANALYSIS ==========")
    print(json.dumps(result, indent=2))


def normalise(raw):
    x = raw.clone().float()
    x[:, 0] /= 80.0
    x[:, 1] /= 80.0
    x[:, 2] /= 45.0
    x[:, 3] = torch.log1p(torch.clamp(x[:, 3], min=0)) / 20.0
    return x


def point_metrics_by_range(y, p, ranges, threshold=0.5):
    bins = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, np.inf)]
    result = {}
    for lo, hi in bins:
        mask = (ranges >= lo) & (ranges < hi)
        key = f"{lo}-{hi if np.isfinite(hi) else 'inf'}m"
        if mask.any():
            result[key] = metrics(y[mask], p[mask], threshold)
        else:
            result[key] = {"count": 0}
    return result


@torch.inference_mode()
def evaluate_stage1_split(split):
    ckpt = torch.load(STAGE1_CKPT, map_location="cpu", weights_only=False)
    model = PAGNNStage1(input_channels=4, hidden_channels=64)
    model.load_state_dict(ckpt["model"])
    model.eval()

    ds = RadarGhostDataset(split=split)
    target_y, target_p, target_ranges = [], [], []
    affinity_y, affinity_p = [], []
    start = time.time()
    ignored_points = 0

    print(f"\n[Stage 1 {split}] Evaluating {len(ds):,} frames.", flush=True)

    for i in range(len(ds)):
        sample = ds[i]
        raw = sample["features"].float()
        labels = sample["labels"]["target_label"].long()
        stage1_labels = sample["labels"]["stage1_target"].long()
        ids = sample["instance_ids"]
        if not torch.is_tensor(ids):
            ids = torch.as_tensor(np.asarray(ids), dtype=torch.long)
        else:
            ids = ids.long()

        if len(raw) == 0:
            continue

        edge_index, _ = build_radius_knn_graph(raw, k=16, radius=4.0)
        output = model(normalise(raw), edge_index)

        prob = torch.sigmoid(output["target_logits"]).cpu().numpy()
        valid = stage1_labels >= 0
        ignored_points += int((~valid).sum())

        if valid.any():
            target_y.extend((stage1_labels[valid] == 1).long().tolist())
            target_p.extend(prob[valid].tolist())

            xy = raw[:, :2]
            sensor = torch.tensor(SENSOR, dtype=xy.dtype)
            ranges = torch.linalg.vector_norm(xy - sensor, dim=1)
            target_ranges.extend(ranges[valid].tolist())

        # Affinity supervision: same positive instance AND same semantic class.
        src, dst = edge_index[0], edge_index[1]
        valid_aff = (
            (stage1_labels[src] == 1)
            & (stage1_labels[dst] == 1)
            & torch.isin(labels[src], torch.tensor([1, 2]))
            & torch.isin(labels[dst], torch.tensor([1, 2]))
            & (ids[src] > 0)
            & (ids[dst] > 0)
        )
        if valid_aff.any():
            affinity_truth = (
                (ids[src[valid_aff]] == ids[dst[valid_aff]])
                & (labels[src[valid_aff]] == labels[dst[valid_aff]])
            ).long()
            affinity_prob = torch.sigmoid(
                output["affinity_logits"][valid_aff]
            ).cpu().numpy()
            affinity_y.extend(affinity_truth.tolist())
            affinity_p.extend(affinity_prob.tolist())

        if (i + 1) % 500 == 0 or i + 1 == len(ds):
            print(
                f"[Stage 1 {split}] {i+1:,}/{len(ds):,} frames | "
                f"target points={len(target_y):,} | "
                f"affinity edges={len(affinity_y):,} | "
                f"{(time.time()-start)/60:.1f} min",
                flush=True,
            )

    target_y = np.asarray(target_y, dtype=np.int64)
    target_p = np.asarray(target_p, dtype=np.float64)
    target_ranges = np.asarray(target_ranges, dtype=np.float64)
    affinity_y = np.asarray(affinity_y, dtype=np.int64)
    affinity_p = np.asarray(affinity_p, dtype=np.float64)

    result = {
        "split": split,
        "checkpoint_epoch": int(ckpt["epoch"]) + 1,
        "target_detection": metrics(target_y, target_p, 0.5),
        "target_detection_range_metrics": point_metrics_by_range(
            target_y, target_p, target_ranges, 0.5
        ),
        "affinity_prediction": metrics(affinity_y, affinity_p, 0.6),
        "affinity_threshold": 0.6,
        "ignored_points_excluded": ignored_points,
        "elapsed_seconds": time.time() - start,
        "note": (
            "Stage 1 target metrics use stage1_target (real and ghost are "
            "both positive). Affinity metrics use only labelled target-target "
            "edges with positive instance IDs and require matching instance "
            "ID AND matching real/ghost class."
        ),
    }

    out = ROOT / f"stage1_{split}_evaluation.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"\n========== STAGE 1 {split.upper()} ==========")
    print(json.dumps(result, indent=2))


def main():
    analyse_stage2()
    evaluate_stage1_split("val")
    evaluate_stage1_split("test")


if __name__ == "__main__":
    main()
