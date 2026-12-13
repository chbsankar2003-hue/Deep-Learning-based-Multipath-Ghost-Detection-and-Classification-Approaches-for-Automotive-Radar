"""
Correct (pooled / micro) binary metrics for rare-class point classification.

Put this file in:  src/metrics.py

Why: averaging F1 per frame gives F1 = 0 for every frame that contains no positive
point (tp = fp = fn = 0), so the mean is capped by the share of frames that contain
ghosts, even for a perfect model. Always accumulate TP/FP/FN over ALL frames first and
compute precision/recall/F1 once.
"""
import numpy as np


class BinaryCounts:
    """Accumulates TP/FP/FN/TN over many frames; compute metrics once at the end."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, predicted, actual):
        predicted = np.asarray(predicted, dtype=bool)
        actual = np.asarray(actual, dtype=bool)
        self.tp += int((predicted & actual).sum())
        self.fp += int((predicted & ~actual).sum())
        self.fn += int((~predicted & actual).sum())
        self.tn += int((~predicted & ~actual).sum())

    def metrics(self):
        p = self.tp / max(self.tp + self.fp, 1)
        r = self.tp / max(self.tp + self.fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-12)
        return {"precision": p, "recall": r, "f1": f1,
                "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn}


def precision_recall_curve(scores, actual):
    """Returns thresholds-sorted precision, recall arrays and average precision (AP)."""
    scores = np.asarray(scores, dtype=np.float64)
    actual = np.asarray(actual, dtype=bool)
    order = np.argsort(-scores, kind="mergesort")
    hits = actual[order]
    tp = np.cumsum(hits)
    fp = np.cumsum(~hits)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(actual.sum()), 1)
    ap = float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))
    return precision, recall, scores[order], ap


def best_f1_threshold(scores, actual):
    precision, recall, sorted_scores, ap = precision_recall_curve(scores, actual)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    i = int(np.argmax(f1))
    return {"threshold": float(sorted_scores[i]), "precision": float(precision[i]),
            "recall": float(recall[i]), "f1": float(f1[i]), "average_precision": ap}
