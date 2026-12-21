"""Positive class is anomaly. AP means average precision, not PR trapezoid area."""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def evaluate(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    if y.ndim != 1 or y.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Expect aligned 1-D labels and finite scores")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both binary classes are required")
    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("Expected scores on [0, 1]")
    pred = scores >= .5
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "positive": int(y.sum()),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, scores)),
            "ap": float(average_precision_score(y, scores))}
