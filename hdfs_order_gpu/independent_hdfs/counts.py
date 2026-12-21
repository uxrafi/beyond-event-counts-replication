"""Order-invariant logistic baseline, both full-trace and retained-token input."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .data import PARTITIONS
from .metrics import evaluate

GRID = (.01, .1, 1., 10., 100.)


def retained_counts(x, vocab_size):
    if x.ndim != 2 or not np.issubdtype(x.dtype, np.integer):
        raise ValueError("Expected a 2-D integer token array")
    if x.size and (x.min() < 0 or x.max() >= vocab_size):
        raise ValueError("Token ID outside vocabulary")
    # Count only actual event templates, not PAD or UNK.
    return np.stack([(x == event).sum(axis=1, dtype=np.int32)
                     for event in range(2, vocab_size)], axis=1)


def compressed_fit_matrix(features, labels):
    # Collapsing identical (counts,label) pairs with multiplicity times
    # balanced-class weights preserves the full L2 logistic objective.
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Training requires both classes")
    packed = np.column_stack((features, labels))
    unique, multiplicity = np.unique(packed, axis=0, return_counts=True)
    target = unique[:, -1].astype(np.int8)
    class_n = np.bincount(labels, minlength=2)
    weights = multiplicity * len(labels) / (2.0 * class_n[target])
    return unique[:, :-1], target, weights


def fit_counts(x_train, y_train, x_val, y_val):
    x_fit, y_fit, weights = compressed_fit_matrix(x_train, y_train)
    best, rows, selected = None, [], None
    for c in GRID:
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=1000, random_state=42)
        model.fit(x_fit, y_fit, sample_weight=weights)
        score = float(roc_auc_score(y_val, model.predict_proba(x_val)[:, 1]))
        rows.append({"C": c, "validation_roc_auc": score})
        if selected is None or score > selected["validation_roc_auc"]:
            selected, best = rows[-1], model
    return best, selected, rows


def run(data: Path, out: Path):
    out.mkdir(parents=True, exist_ok=False)
    size = len(json.loads((data / "vocab.json").read_text()))
    y = {s: np.load(data / f"y_{s}.npy", allow_pickle=False) for s in PARTITIONS}
    result = {}
    for variant in ("full", "retained"):
        features = {}
        for s in PARTITIONS:
            if variant == "full":
                features[s] = np.load(data / f"full_counts_{s}.npy", allow_pickle=False)
            else:
                x = np.load(data / f"X_{s}.npy", mmap_mode="r", allow_pickle=False)
                features[s] = retained_counts(x, size)
        model, selected, grid = fit_counts(features["train"], y["train"], features["val"], y["val"])
        predictions = model.predict_proba(features["test"])[:, 1]
        np.save(out / f"{variant}_test_scores.npy", predictions)
        np.savez(out / f"{variant}_coefficients.npz", coefficients=model.coef_, intercept=model.intercept_)
        result[variant] = {"selected": selected, "grid": grid, "test": evaluate(y["test"], predictions)}
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.data, a.out), indent=2))


if __name__ == "__main__":
    main()
