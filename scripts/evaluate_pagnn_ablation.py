import json
from pathlib import Path
import argparse

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
)

from src.models.pagnn_paper import PAGNNStage2

ROOT = Path("outputs/pagnn_paper_final")
CACHE = ROOT / "stage2_cache"
OUT = ROOT / "stage2" / "inference_ablation.json"
DEVICE = "cpu"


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
    checkpoint_path = ROOT / "stage2" / "best_model.pth"
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    state = find_state_dict(checkpoint)
    if state is None:
        raise RuntimeError(
            f"Could not find model state dict in {checkpoint_path}. "
            f"Top-level keys: {list(checkpoint) if isinstance(checkpoint, dict) else type(checkpoint)}"
        )

    # Handle checkpoints saved from DataParallel, if applicable.
    state = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state.items()
    }

    model = PAGNNStage2(input_channels=8, hidden_channels=64)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_records(split):
    records = []
    paths = sorted((CACHE / split).glob("shard_*.pt"))
    if not paths:
        raise RuntimeError(f"No cache shards found for {split}")
    for path in paths:
        records.extend(torch.load(path, map_location="cpu", weights_only=False))
    return [
        r for r in records
        if len(r["X"]) and bool((r["Y"] >= 0).any())
    ]


def predict(model, records, mean, std, variant):
    ys, probs = [], []
    total_spatial = total_reflection = 0

    with torch.inference_mode():
        for r in records:
            mask = r["Y"] >= 0
            if not bool(mask.any()):
                continue

            spatial = r["spatial"]
            reflection = r["reflection"]
            consistency = r["consistency"]

            if variant == "no_reflection":
                reflection = torch.empty((2, 0), dtype=torch.long)
                consistency = torch.empty((0,), dtype=torch.float32)
            elif variant == "no_physics":
                # A constant physics bias across a node's incoming edges
                # does not change their relative attention weights.
                consistency = torch.zeros_like(consistency)
            elif variant == "no_spatial":
                spatial = torch.empty((2, 0), dtype=torch.long)

            x = (r["X"].float() - mean) / std
            output = model(x, spatial, reflection, consistency)
            p = torch.sigmoid(output["ghost_logits"]).cpu().numpy()

            ys.extend(r["Y"][mask].cpu().numpy().tolist())
            probs.extend(p[mask.cpu().numpy()].tolist())

            total_spatial += int(spatial.shape[1])
            total_reflection += int(reflection.shape[1])

    return (
        np.asarray(ys, dtype=np.int64),
        np.asarray(probs, dtype=np.float64),
        total_spatial,
        total_reflection,
    )


def choose_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    if len(thresholds) == 0:
        return 0.5
    f1 = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    return float(thresholds[int(np.nanargmax(f1))])


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(np.int64)
    return {
        "threshold_selected_on_validation": float(threshold),
        "objects": int(len(y)),
        "ghost_precision": float(precision_score(y, pred, zero_division=0)),
        "ghost_recall": float(recall_score(y, pred, zero_division=0)),
        "ghost_f1": float(f1_score(y, pred, labels=[0, 1], zero_division=0)),
        "macro_f1": float(f1_score(
            y, pred, labels=[0, 1], average="macro", zero_division=0
        )),
        "accuracy": float(accuracy_score(y, pred)),
        "ghost_average_precision": (
            float(average_precision_score(y, p))
            if len(np.unique(y)) == 2 else None
        ),
        "confusion_matrix_real_ghost": confusion_matrix(
            y, pred, labels=[0, 1]
        ).tolist(),
    }


def main():
    global ROOT, CACHE, OUT
    parser = argparse.ArgumentParser(description="PAGNN inference-time ablation")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    ROOT = args.root
    CACHE = ROOT / "stage2_cache"
    OUT = ROOT / "stage2" / "inference_ablation.json"

    print(f"Loading Stage 2 checkpoint and cached graphs from {ROOT}...", flush=True)
    model = load_model()

    # Feature statistics are stored in the Stage 2 checkpoint.
    checkpoint_for_scaler = torch.load(
        ROOT / "stage2" / "best_model.pth",
        map_location="cpu", weights_only=False
    )
    mean = checkpoint_for_scaler["feature_mean"].float()
    std = checkpoint_for_scaler["feature_std"].float()

    val_records = load_records("val")
    test_records = load_records("test")
    print(
        f"Validation graphs: {len(val_records):,} | "
        f"Test graphs: {len(test_records):,}",
        flush=True,
    )

    variants = {
        "full_model": "All graph components",
        "no_reflection": "Reflection edges removed",
        "no_physics": "Physics-consistency variation removed",
        "no_spatial": "Spatial edges removed",
    }

    results = {}
    for variant, description in variants.items():
        print(f"\nEvaluating: {variant} — {description}", flush=True)

        y_val, p_val, val_spatial, val_reflection = predict(
            model, val_records, mean, std, variant
        )
        threshold = choose_threshold(y_val, p_val)

        y_test, p_test, test_spatial, test_reflection = predict(
            model, test_records, mean, std, variant
        )

        results[variant] = {
            "description": description,
            "validation": metrics(y_val, p_val, threshold),
            "test": metrics(y_test, p_test, threshold),
            "test_spatial_edges_used": test_spatial,
            "test_reflection_edges_used": test_reflection,
        }

        m = results[variant]["test"]
        print(
            f"threshold={threshold:.4f} | "
            f"test ghost F1={m['ghost_f1']:.4f} | "
            f"AP={m['ghost_average_precision']:.4f} | "
            f"macro F1={m['macro_f1']:.4f}",
            flush=True,
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2))

    print("\n========== ABLATION SUMMARY ==========")
    print(f"{'Variant':<20} {'Ghost F1':>10} {'Ghost AP':>10} {'Macro F1':>10}")
    for name, result in results.items():
        m = result["test"]
        ap = m["ghost_average_precision"]
        print(
            f"{name:<20} {m['ghost_f1']:>10.4f} "
            f"{(ap if ap is not None else float('nan')):>10.4f} "
            f"{m['macro_f1']:>10.4f}"
        )

    print(f"\nDetailed results saved to: {OUT}")
    print(
        "\nNOTE: These are inference-time diagnostic ablations. "
        "They do not replace separately retrained ablation models."
    )


if __name__ == "__main__":
    main()
