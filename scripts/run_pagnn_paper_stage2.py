#!/usr/bin/env python3
"""Prepare, train and evaluate the paper-aligned PAGNN Stage 2 on Radar Ghost Dataset."""

import argparse
import inspect
import json
import time
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.datasets.radar_ghost_dataset import RadarGhostDataset
from src.models.pagnn_paper import PAGNNStage1, PAGNNStage2
from src.graph.graph_builder import build_radius_knn_graph
from src.graph.pagnn_paper_graph import build_frame_paper_graph
from src.geometry.pagnn_preprocessing import prepare_pagnn_frame


ROOT = Path(os.environ.get("PAGNN_ROOT", "outputs/pagnn_paper_corrected"))
SEED = int(os.environ.get("PAGNN_SEED", "42"))
STAGE1_CKPT = ROOT / "stage1" / "best_model.pth"
CACHE_ROOT = ROOT / "stage2_cache"
STAGE2_ROOT = ROOT / "stage2"

DEVICE = torch.device("cpu")
SENSOR = (3.624, 0.0)


def normalise_points(raw):
    """Keep Stage 1 input scaling consistent with the existing training pipeline."""
    x = raw.clone().float()
    x[:, 0] /= 80.0
    x[:, 1] /= 80.0
    x[:, 2] /= 45.0
    x[:, 3] = torch.log1p(torch.clamp(x[:, 3], min=0)) / 20.0
    return x


def make_stage1():
    checkpoint = torch.load(
        STAGE1_CKPT, map_location="cpu", weights_only=False
    )
    model = PAGNNStage1(input_channels=4, hidden_channels=64)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def cache_split(split, max_frames=0, shard_size=250):
    """Run frozen Stage 1 and save Stage 2 object graphs in manageable shards."""
    out_dir = CACHE_ROOT / split
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reuse completed cache rather than rebuilding it.
    existing = sorted(out_dir.glob("shard_*.pt"))
    if existing and (out_dir / "summary.json").exists():
        print(f"[{split}] Completed cache exists: {len(existing)} shards. Skipping.")
        return

    dataset = RadarGhostDataset(split=split)
    count = len(dataset) if not max_frames else min(len(dataset), max_frames)
    model, checkpoint = make_stage1()

    print(f"\n[{split}] Preparing {count:,} frames on CPU.")
    print(f"[{split}] Stage 1 checkpoint epoch: {checkpoint['epoch'] + 1}")

    shard = []
    shard_id = 0
    frames_with_nodes = 0
    total_nodes = 0
    total_spatial_edges = 0
    total_reflection_edges = 0
    start = time.time()

    with torch.inference_mode():
        for i in range(count):
            sample = dataset[i]
            raw_original = sample["features"].float().cpu().numpy()

            if raw_original.ndim != 2 or raw_original.shape[1] != 4:
                continue

            raw_np, original_indices, reflectors = prepare_pagnn_frame(
                raw_original
            )

            if len(raw_np) < 2:
                continue

            raw = torch.as_tensor(raw_np, dtype=torch.float32)
            original_idx = torch.as_tensor(
                original_indices, dtype=torch.long
            )

            labels = sample["labels"]["target_label"].long()[original_idx]

            point_edges, _ = build_radius_knn_graph(
                raw, k=16, radius=4.0
            )
            if point_edges.numel() == 0:
                continue

            predictions = model(normalise_points(raw), point_edges)

            target_prob = torch.sigmoid(predictions["target_logits"])
            affinity_prob = torch.sigmoid(predictions["affinity_logits"])

            graph = build_frame_paper_graph(
                raw=raw,
                target_prob=target_prob,
                affinity_prob=affinity_prob,
                edge_index=point_edges,
                point_labels=labels,
                sensor=SENSOR,
                reflectors=reflectors,
            )

            if graph is None:
                continue

            X = np.asarray(graph["X"], dtype=np.float32)
            Y = np.asarray(graph["Y"], dtype=np.int64)
            spatial = np.asarray(graph["spatial_edge_index"], dtype=np.int64)
            reflection = np.asarray(graph["reflection_edge_index"], dtype=np.int64)
            consistency = np.asarray(graph["physics_consistency"], dtype=np.float32)
            centres = np.asarray(graph["centres"], dtype=np.float32)

            if X.ndim != 2 or X.shape[1] != 8 or len(X) != len(Y):
                raise RuntimeError(
                    f"Unexpected graph format at {sample['sequence']} "
                    f"frame {sample['frame_id']}: X={X.shape}, Y={Y.shape}"
                )

            # Ignore ambiguous/unlabelled object clusters.
            Y = np.where(np.isin(Y, [0, 1]), Y, -1)

            record = {
                "X": torch.from_numpy(X),
                "Y": torch.from_numpy(Y),
                "spatial": torch.from_numpy(spatial).long(),
                "reflection": torch.from_numpy(reflection).long(),
                "consistency": torch.from_numpy(consistency),
                "centres": torch.from_numpy(centres),
                "sequence": str(sample["sequence"]),
                "frame_id": int(sample["frame_id"]),
            }
            shard.append(record)

            if len(X):
                frames_with_nodes += 1
                total_nodes += len(X)
                total_spatial_edges += spatial.shape[1]
                total_reflection_edges += reflection.shape[1]

            if len(shard) >= shard_size:
                torch.save(shard, out_dir / f"shard_{shard_id:05d}.pt")
                shard_id += 1
                shard = []

            if (i + 1) % 500 == 0 or i + 1 == count:
                elapsed = time.time() - start
                print(
                    f"[{split}] {i+1:,}/{count:,} frames | "
                    f"objects={total_nodes:,} | "
                    f"spatial_edges={total_spatial_edges:,} | "
                    f"reflection_edges={total_reflection_edges:,} | "
                    f"{elapsed/60:.1f} min",
                    flush=True,
                )

    if shard:
        torch.save(shard, out_dir / f"shard_{shard_id:05d}.pt")

    summary = {
        "split": split,
        "frames_processed": count,
        "frames_with_objects": frames_with_nodes,
        "object_nodes": total_nodes,
        "spatial_edges": total_spatial_edges,
        "reflection_edges": total_reflection_edges,
        "elapsed_seconds": time.time() - start,
        "stage1_checkpoint": str(STAGE1_CKPT),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[{split}] Cache summary:\n{json.dumps(summary, indent=2)}")


def load_records(split):
    paths = sorted((CACHE_ROOT / split).glob("shard_*.pt"))
    records = []
    for path in paths:
        records.extend(torch.load(path, map_location="cpu", weights_only=False))
    return records


def create_stage2():
    """Construct Stage 2 while accommodating the model's declared constructor names."""
    signature = inspect.signature(PAGNNStage2.__init__)
    params = signature.parameters
    kwargs = {}

    for name in ("input_channels", "input_dim", "in_channels", "node_channels"):
        if name in params:
            kwargs[name] = 8
            break

    for name in ("hidden_channels", "hidden_dim", "hidden", "channels"):
        if name in params:
            kwargs[name] = 64
            break

    return PAGNNStage2(**kwargs)


def get_logits(output):
    if torch.is_tensor(output):
        return output.reshape(-1)
    if isinstance(output, dict):
        for key in ("ghost_logits", "logits", "output", "predictions"):
            if key in output:
                return output[key].reshape(-1)
    raise TypeError(
        f"Cannot identify Stage 2 logits from output type {type(output)}"
    )


def focal_loss(logits, targets, alpha=0.75, gamma=2.0):
    """Binary focal loss; positive class is ghost."""
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, targets.float(), reduction="none"
    )
    probabilities = torch.sigmoid(logits)
    pt = torch.where(targets == 1, probabilities, 1.0 - probabilities)
    alpha_t = torch.where(
        targets == 1,
        torch.full_like(pt, alpha),
        torch.full_like(pt, 1.0 - alpha),
    )
    return (alpha_t * (1.0 - pt).pow(gamma) * bce).mean()


def valid_records(records):
    return [
        r for r in records
        if len(r["X"]) > 0 and bool((r["Y"] >= 0).any())
    ]


def fit_feature_scaler(records):
    arrays = [
        r["X"][r["Y"] >= 0].numpy()
        for r in records
        if len(r["X"]) and bool((r["Y"] >= 0).any())
    ]
    if not arrays:
        raise RuntimeError("No labelled Stage 2 training objects were cached.")
    values = np.concatenate(arrays, axis=0)
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std[std < 1e-6] = 1.0
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(
        std, dtype=torch.float32
    )


def forward_record(model, record, mean, std):
    x = (record["X"].float() - mean) / std
    output = model(
        x,
        record["spatial"],
        record["reflection"],
        record["consistency"],
    )
    return get_logits(output)


@torch.no_grad()
def collect_predictions(model, records, mean, std):
    model.eval()
    all_y, all_p, all_range = [], [], []
    elapsed = 0.0
    processed_frames = 0

    for record in records:
        mask = record["Y"] >= 0
        if not bool(mask.any()):
            continue

        t0 = time.perf_counter()
        logits = forward_record(model, record, mean, std)
        elapsed += time.perf_counter() - t0
        processed_frames += 1

        if len(logits) != len(record["Y"]):
            raise RuntimeError(
                f"Stage 2 returned {len(logits)} logits for "
                f"{len(record['Y'])} objects."
            )

        probabilities = torch.sigmoid(logits)
        centres = record["centres"].float()
        ranges = torch.linalg.vector_norm(
            centres - torch.tensor(SENSOR, dtype=torch.float32), dim=1
        )

        all_y.extend(record["Y"][mask].tolist())
        all_p.extend(probabilities[mask].tolist())
        all_range.extend(ranges[mask].tolist())

    return (
        np.asarray(all_y, dtype=np.int64),
        np.asarray(all_p, dtype=np.float64),
        np.asarray(all_range, dtype=np.float64),
        elapsed,
        processed_frames,
    )


def calculate_metrics(y, p, threshold=0.5):
    pred = (p >= threshold).astype(np.int64)
    result = {
        "threshold": float(threshold),
        "objects": int(len(y)),
        "precision_ghost": float(precision_score(y, pred, zero_division=0)),
        "recall_ghost": float(recall_score(y, pred, zero_division=0)),
        "f1_ghost": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(
            y, pred, labels=[0, 1]
        ).tolist(),
    }
    result["average_precision_ghost"] = (
        float(average_precision_score(y, p))
        if len(np.unique(y)) == 2 else None
    )
    return result


def train(epochs=20, lr=1e-3):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    print(f"Stage 2 random seed: {SEED}", flush=True)
    train_records = valid_records(load_records("train"))
    val_records = valid_records(load_records("val"))

    if not train_records or not val_records:
        raise RuntimeError("Train/validation graph cache is empty.")

    mean, std = fit_feature_scaler(train_records)
    STAGE2_ROOT.mkdir(parents=True, exist_ok=True)
    torch.save({"mean": mean, "std": std}, STAGE2_ROOT / "feature_scaler.pt")

    model = create_stage2().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_ap = -1.0
    history = []
    print(f"Stage 2 parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training graphs: {len(train_records):,}")
    print(f"Validation graphs: {len(val_records):,}")

    for epoch in range(epochs):
        model.train()
        losses = []
        start = time.time()

        # Deterministic order; graph-level stochasticity comes from training.
        for record in train_records:
            mask = record["Y"] >= 0
            if not bool(mask.any()):
                continue

            optimizer.zero_grad(set_to_none=True)
            logits = forward_record(model, record, mean, std)
            targets = record["Y"].float()

            if len(logits) != len(targets):
                raise RuntimeError("Stage 2 output dimension mismatch.")

            loss = focal_loss(logits[mask], targets[mask])
            if not torch.isfinite(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach()))

        y, p, _, _, _ = collect_predictions(model, val_records, mean, std)
        metrics = calculate_metrics(y, p, threshold=0.5)
        mean_loss = float(np.mean(losses)) if losses else None

        row = {
            "epoch": epoch + 1,
            "train_focal_loss": mean_loss,
            "validation": metrics,
            "epoch_seconds": time.time() - start,
        }
        history.append(row)

        print(
            f"Epoch {epoch+1:02d}/{epochs} | "
            f"loss={mean_loss} | "
            f"val AP={metrics['average_precision_ghost']} | "
            f"val F1={metrics['f1_ghost']:.4f} | "
            f"val macro-F1={metrics['macro_f1']:.4f}",
            flush=True,
        )

        ap = metrics["average_precision_ghost"]
        score = -1.0 if ap is None else ap
        if score > best_ap:
            best_ap = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "validation_metrics": metrics,
                    "feature_mean": mean,
                    "feature_std": std,
                    "args": {"epochs": epochs, "lr": lr, "seed": SEED, "root": str(ROOT)},
                },
                STAGE2_ROOT / "best_model.pth",
            )

        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "history": history,
            },
            STAGE2_ROOT / "last_checkpoint.pth",
        )

        (STAGE2_ROOT / "training_history.json").write_text(
            json.dumps(history, indent=2)
        )

    print(f"\nBest validation ghost AP: {best_ap:.6f}")
    print(f"Best checkpoint: {STAGE2_ROOT / 'best_model.pth'}")


def evaluate(split):
    records = valid_records(load_records(split))
    if not records:
        raise RuntimeError(f"No valid graphs found for split {split}.")

    checkpoint = torch.load(
        STAGE2_ROOT / "best_model.pth",
        map_location="cpu",
        weights_only=False,
    )
    model = create_stage2()
    model.load_state_dict(checkpoint["model"])
    model.eval()

    mean = checkpoint["feature_mean"]
    std = checkpoint["feature_std"]

    y, p, ranges, elapsed, frames = collect_predictions(
        model, records, mean, std
    )
    metrics = calculate_metrics(y, p, threshold=0.5)

    # Range analysis is object-level and uses the same fixed threshold.
    bins = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, np.inf)]
    range_metrics = {}
    for low, high in bins:
        mask = (ranges >= low) & (ranges < high)
        key = f"{low}-{high if np.isfinite(high) else 'inf'}m"
        if mask.any():
            range_metrics[key] = calculate_metrics(y[mask], p[mask], 0.5)
        else:
            range_metrics[key] = {"objects": 0}

    result = {
        "split": split,
        "best_checkpoint_epoch": checkpoint["epoch"],
        "metrics": metrics,
        "range_metrics": range_metrics,
        "model_parameters": sum(p.numel() for p in model.parameters()),
        "inference_seconds": elapsed,
        "processed_graphs": frames,
        "mean_inference_ms_per_graph": (
            1000.0 * elapsed / frames if frames else None
        ),
        "note": (
            "Object-cluster-level metrics. They are not directly comparable "
            "to point-level metrics or paper metrics unless evaluation "
            "protocols and matching rules are identical."
        ),
    }

    out = STAGE2_ROOT / f"{split}_evaluation.json"
    out.write_text(json.dumps(result, indent=2))
    np.savez_compressed(
        STAGE2_ROOT / f"{split}_predictions.npz",
        labels=y,
        probabilities=p,
        ranges=ranges,
    )
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["prepare", "train", "evaluate", "all"]
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-frames", type=int, default=0,
                        help="0 means all frames; useful only for a quick trial.")
    args = parser.parse_args()

    if args.command in ("prepare", "all"):
        for split in ("train", "val", "test"):
            cache_split(split, max_frames=args.max_frames)

    if args.command in ("train", "all"):
        train(epochs=args.epochs, lr=args.lr)

    if args.command in ("evaluate", "all"):
        # Test is evaluated only after the validation-selected checkpoint exists.
        evaluate("val")
        evaluate("test")


if __name__ == "__main__":
    main()
