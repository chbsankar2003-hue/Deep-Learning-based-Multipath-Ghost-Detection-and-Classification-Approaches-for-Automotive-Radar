import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

runner_path = ROOT / "scripts/run_pagnn_paper_stage2.py"
spec = importlib.util.spec_from_file_location("stage2_runner_audit", runner_path)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

print("=" * 75)
print("PAGNN REFLECTION-ATTENTION AUDIT")
print("=" * 75)

print("Experiment root:", runner.ROOT)
print("Stage 2 output:", runner.STAGE2_ROOT)

def audit_split(split):
    records = runner.valid_records(runner.load_records(split))

    class_counts = {0: 0, 1: 0}
    total_nodes = 0
    total_edges = 0
    nodes_zero = 0
    nodes_one = 0
    nodes_multiple = 0
    edges_to_multiple_nodes = 0
    consistency_values = []

    for record in records:
        x = record["X"]
        y = record["Y"]
        edge = record["reflection"].long()
        consistency = record["consistency"].reshape(-1).float()

        n = len(x)
        total_nodes += n

        valid_y = y[y >= 0]
        for cls in (0, 1):
            class_counts[cls] += int((valid_y == cls).sum())

        if edge.numel() == 0:
            continue

        if edge.ndim != 2 or edge.shape[0] != 2:
            raise RuntimeError(f"Unexpected reflection edge shape: {edge.shape}")

        if edge.shape[1] != len(consistency):
            raise RuntimeError("Reflection edge/consistency count mismatch.")

        destination = edge[1]
        indegree = torch.bincount(destination, minlength=n)

        zero = int((indegree == 0).sum())
        one = int((indegree == 1).sum())
        multiple = int((indegree > 1).sum())

        nodes_zero += zero
        nodes_one += one
        nodes_multiple += multiple
        total_edges += edge.shape[1]

        multi_destination_mask = indegree[destination] > 1
        edges_to_multiple_nodes += int(multi_destination_mask.sum())

        consistency_values.extend(consistency.tolist())

    denominator = max(nodes_zero + nodes_one + nodes_multiple, 1)

    result = {
        "split": split,
        "graphs": len(records),
        "label_counts": {
            "real": class_counts[0],
            "ghost": class_counts[1],
        },
        "nodes": total_nodes,
        "reflection_edges": total_edges,
        "nodes_zero_incoming": nodes_zero,
        "nodes_one_incoming": nodes_one,
        "nodes_multiple_incoming": nodes_multiple,
        "fraction_nodes_multiple_incoming": nodes_multiple / denominator,
        "edges_to_multiple_incoming_nodes": edges_to_multiple_nodes,
        "fraction_edges_to_multiple_incoming_nodes": (
            edges_to_multiple_nodes / total_edges if total_edges else 0.0
        ),
        "physics_consistency": (
            {
                "mean": float(np.mean(consistency_values)),
                "std": float(np.std(consistency_values)),
                "min": float(np.min(consistency_values)),
                "max": float(np.max(consistency_values)),
            } if consistency_values else None
        ),
    }

    print(f"\n{split.upper()}")
    print("-" * 60)
    print(json.dumps(result, indent=2))
    return result

results = {
    "train": audit_split("train"),
    "validation": audit_split("val"),
}

history_path = runner.STAGE2_ROOT / "training_history.json"

if history_path.exists():
    history = json.loads(history_path.read_text())
    best = max(
        history,
        key=lambda row: (
            row.get("validation", {}).get("average_precision_ghost")
            if row.get("validation", {}).get("average_precision_ghost")
            is not None else -1
        )
    )
    print("\nBEST STAGE 2 TRAINING EPOCH")
    print(json.dumps(best, indent=2))
    results["best_training_epoch"] = best

out = ROOT / "outputs/rgd_improvement/reflection_attention_audit.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(results, indent=2))

print("\nSaved:", out)
print("No model, checkpoint, prediction or cache was modified.")
