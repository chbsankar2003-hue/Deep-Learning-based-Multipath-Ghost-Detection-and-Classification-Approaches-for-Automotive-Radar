import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    average_precision_score,
)

ROOTS = {
    42: Path("outputs/pagnn_paper_corrected"),
    43: Path("outputs/pagnn_paper_seed43"),
    44: Path("outputs/pagnn_paper_seed44"),
}

BETAS = [1.0, 1.5, 2.0]
results = {}

print("=" * 75)
print("VALIDATION-ONLY THRESHOLD ANALYSIS")
print("Test predictions will NOT be used.")
print("=" * 75)

for seed, root in ROOTS.items():
    pred_path = root / "stage2" / "val_predictions.npz"
    metrics_path = Path(
        f"outputs/rgd_multiseed_final/seed{seed}_final_metrics.json"
    )

    data = np.load(pred_path)
    y = data["labels"].astype(int)
    p = data["probabilities"].astype(float)

    original = json.loads(metrics_path.read_text())
    old_threshold = float(original["validation_selected_threshold"])

    precision_curve, recall_curve, thresholds = (
        precision_recall_curve(y, p)
    )

    seed_results = {
        "seed": seed,
        "objects": int(len(y)),
        "original_f1_threshold": old_threshold,
        "original_validation": {},
        "candidate_thresholds": {},
        "average_precision": float(average_precision_score(y, p)),
    }

    def calculate(t):
        pred = (p >= t).astype(int)
        return {
            "threshold": float(t),
            "precision": float(precision_score(
                y, pred, zero_division=0
            )),
            "recall": float(recall_score(
                y, pred, zero_division=0
            )),
            "f1": float(f1_score(
                y, pred, zero_division=0
            )),
            "f1_5": float(fbeta_score(
                y, pred, beta=1.5, zero_division=0
            )),
            "f2": float(fbeta_score(
                y, pred, beta=2.0, zero_division=0
            )),
            "predicted_ghosts": int(pred.sum()),
        }

    seed_results["original_validation"] = calculate(old_threshold)

    for beta in BETAS:
        scores = []
        for threshold in thresholds:
            pred = (p >= threshold).astype(int)
            scores.append(
                fbeta_score(
                    y, pred, beta=beta, zero_division=0
                )
            )

        best_idx = int(np.argmax(scores))
        best_threshold = float(thresholds[best_idx])

        seed_results["candidate_thresholds"][f"F{beta:g}"] = (
            calculate(best_threshold)
        )

    results[str(seed)] = seed_results

    print(f"\nSEED {seed}")
    print("-" * 60)
    print(f"Objects: {len(y)}")
    print(f"Validation AP: {seed_results['average_precision']:.4f}")
    print(f"Original threshold: {old_threshold:.4f}")

    for name, item in seed_results["candidate_thresholds"].items():
        print(
            f"{name:5s} | threshold={item['threshold']:.4f} "
            f"| P={item['precision']:.4f} "
            f"| R={item['recall']:.4f} "
            f"| F1={item['f1']:.4f} "
            f"| F1.5={item['f1_5']:.4f} "
            f"| F2={item['f2']:.4f} "
            f"| predicted ghosts={item['predicted_ghosts']}"
        )

output = {
    "purpose": "Validation-only threshold operating-point analysis",
    "test_data_used": False,
    "betas": BETAS,
    "seeds": results,
}

out = Path("outputs/rgd_improvement/validation_threshold_analysis.json")
out.write_text(json.dumps(output, indent=2))

print("\n" + "=" * 75)
print(f"Saved: {out}")
print("No model checkpoints or original predictions were modified.")
print("=" * 75)
