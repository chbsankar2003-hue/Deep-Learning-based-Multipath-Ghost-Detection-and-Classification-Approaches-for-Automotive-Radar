from pathlib import Path
import json
import numpy as np
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
)

ROOTS = {
    42: Path("outputs/pagnn_paper_corrected/stage2"),
    43: Path("outputs/pagnn_paper_seed43/stage2"),
    44: Path("outputs/pagnn_paper_seed44/stage2"),
}

OUT = Path("outputs/rgd_multiseed_final")
OUT.mkdir(parents=True, exist_ok=True)


def choose_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)

    if len(thresholds) == 0:
        return 0.5

    f1 = (
        2 * precision[:-1] * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )

    best = np.flatnonzero(f1 == np.nanmax(f1))
    # Prefer the higher threshold when validation F1 is tied.
    return float(thresholds[best[-1]])


def calculate_metrics(y, p, threshold):
    pred = (p >= threshold).astype(np.int64)

    result = {
        "threshold": float(threshold),
        "objects": int(len(y)),
        "precision_ghost": float(
            precision_score(y, pred, zero_division=0)
        ),
        "recall_ghost": float(
            recall_score(y, pred, zero_division=0)
        ),
        "f1_ghost": float(
            f1_score(y, pred, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y, pred, labels=[0, 1],
                     average="macro", zero_division=0)
        ),
        "accuracy": float(accuracy_score(y, pred)),
        "confusion_matrix": confusion_matrix(
            y, pred, labels=[0, 1]
        ).tolist(),
        "average_precision_ghost": (
            float(average_precision_score(y, p))
            if len(np.unique(y)) == 2 else None
        ),
    }
    return result


def range_metrics(y, p, ranges, threshold):
    bins = [
        (0, 10), (10, 20), (20, 30),
        (30, 40), (40, 50), (50, np.inf),
    ]
    result = {}

    for low, high in bins:
        mask = (ranges >= low) & (ranges < high)
        key = f"{low}-{high if np.isfinite(high) else 'inf'}m"

        if not mask.any():
            result[key] = {"objects": 0}
        else:
            result[key] = calculate_metrics(
                y[mask], p[mask], threshold
            )

    return result


def load_predictions(folder, split):
    path = folder / f"{split}_predictions.npz"

    if not path.exists():
        raise FileNotFoundError(str(path))

    data = np.load(path)
    return (
        data["labels"].astype(np.int64),
        data["probabilities"].astype(np.float64),
        data["ranges"].astype(np.float64),
    )


def main():
    all_results = {}
    missing = []

    for seed, folder in ROOTS.items():
        print(f"\n========== SEED {seed} ==========", flush=True)

        try:
            vy, vp, _ = load_predictions(folder, "val")
            ty, tp, tr = load_predictions(folder, "test")
        except Exception as exc:
            missing.append({"seed": seed, "reason": str(exc)})
            print(f"INCOMPLETE: {exc}", flush=True)
            continue

        threshold = choose_threshold(vy, vp)

        result = {
            "seed": seed,
            "validation_selected_threshold": threshold,
            "validation": calculate_metrics(vy, vp, threshold),
            "test": calculate_metrics(ty, tp, threshold),
            "test_at_threshold_0_5": calculate_metrics(ty, tp, 0.5),
            "test_range_metrics": range_metrics(
                ty, tp, tr, threshold
            ),
            "protocol": (
                "Threshold selected by maximising validation ghost F1 "
                "and frozen before test evaluation. Object-cluster-level "
                "binary real/ghost classification."
            ),
        }

        all_results[str(seed)] = result

        seed_out = OUT / f"seed{seed}_final_metrics.json"
        seed_out.write_text(json.dumps(result, indent=2))

        print(json.dumps({
            "seed": seed,
            "threshold": threshold,
            "test": result["test"],
        }, indent=2), flush=True)

    metric_names = [
        "precision_ghost",
        "recall_ghost",
        "f1_ghost",
        "macro_f1",
        "accuracy",
        "average_precision_ghost",
    ]

    aggregate = {}
    for name in metric_names:
        values = [
            all_results[str(seed)]["test"][name]
            for seed in ROOTS
            if str(seed) in all_results
            and all_results[str(seed)]["test"][name] is not None
        ]

        if values:
            aggregate[name] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1))
                if len(values) > 1 else 0.0,
                "individual_seed_values": values,
            }

    summary = {
        "complete_three_seed_evaluation": len(all_results) == 3,
        "seeds_completed": sorted(int(k) for k in all_results),
        "missing_or_incomplete": missing,
        "per_seed": all_results,
        "test_metric_mean_and_sample_std": aggregate,
        "important_note": (
            "Mean and standard deviation are across independent seeds. "
            "They are not confidence intervals. The evaluation is "
            "object-cluster-level and should not be directly compared "
            "with paper metrics unless the matching and evaluation "
            "protocols are identical."
        ),
    }

    output = OUT / "three_seed_summary.json"
    output.write_text(json.dumps(summary, indent=2))

    print("\n========== MULTI-SEED SUMMARY ==========")
    print(json.dumps({
        "complete": summary["complete_three_seed_evaluation"],
        "seeds_completed": summary["seeds_completed"],
        "missing": missing,
        "test_metric_mean_and_sample_std": aggregate,
        "output": str(output),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
