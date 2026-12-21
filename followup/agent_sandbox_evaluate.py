"""Future learned-model evaluator for the synthetic precedence pilot.

Consumes independent validation/test score files keyed by view_id; never fits
a classifier. Selects a frozen two-threshold operating point on validation
only, evaluates test scores by mask, and reports pair ranking and checker
triage separately. Input files may be shuffled; joins are by exact ID.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score
if __package__:
    from .agent_sandbox import MASKS, VIOLATION, UNKNOWN
else:
    from agent_sandbox import MASKS, VIOLATION, UNKNOWN

TARGET_RECALL = 0.95
MAX_ABSTENTION = 0.20
THRESHOLDS = np.linspace(0, 1, 21)
FLAG, NOFLAG, ABSTAIN = "suspected_violation", "not_flagged", "abstain"


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def align(labels, scores):
    index = {r["view_id"]: float(r["score"]) for r in scores}
    label_ids = {r["view_id"] for r in labels}
    if len(index) != len(scores) or len(label_ids) != len(labels) or set(index) != label_ids:
        raise ValueError("score IDs must match label IDs exactly and uniquely")
    v = np.array([index[r["view_id"]] for r in labels], dtype=float)
    if not np.isfinite(v).all() or np.any((v < 0) | (v > 1)):
        raise ValueError("scores must be finite within [0,1]")
    return v


def decision(scores, low, high):
    if not 0 <= low <= high <= 1:
        raise ValueError("invalid thresholds")
    return np.where(scores >= high, FLAG, np.where(scores < low, NOFLAG, ABSTAIN))


def metric_summary(y, detected, unresolved, scores=None):
    y = np.asarray(y, dtype=int)
    detected, unresolved = np.asarray(detected, bool), np.asarray(unresolved, bool)
    tp = int(np.sum((y == 1) & detected))
    fp = int(np.sum((y == 0) & detected))
    pos, neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    fn, tn = pos-tp, neg-fp  # unresolved treated as not detected, not compliance
    prec = tp/(tp+fp) if tp+fp else 0.0
    recall = tp/pos if pos else None
    f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0
    return {
        "n": len(y), "positive": pos, "negative": neg,
        "tp": tp, "fp": fp, "missed_violations_including_unresolved": fn,
        "compliant_not_detected_including_unresolved": tn,
        "precision": prec, "recall": recall, "f1": f1,
        "false_positive_rate": fp/neg if neg else None,
        "unresolved": int(np.sum(unresolved)),
        "unresolved_rate": float(np.mean(unresolved)) if len(y) else None,
        "average_precision": float(average_precision_score(y, scores))
            if scores is not None and pos and neg else None,
    }


def choose_thresholds(labels, scores, target_recall=TARGET_RECALL,
                      max_abstention=MAX_ABSTENTION):
    """Freeze on validation only; highest F1, then precision, then less abstention.

    The fixed grid and deterministic tie-breaks are proposed pilot defaults.
    Any future revision must be frozen before inspecting the test scores.
    """
    y = np.array([r["label"] for r in labels], dtype=int)
    if set(y) != {0,1}:
        raise ValueError("validation requires both classes")
    best = None
    for high in THRESHOLDS:
        for low in THRESHOLDS[THRESHOLDS <= high]:
            d = decision(scores, low, high)
            m = metric_summary(y, d == FLAG, d == ABSTAIN)
            if m["recall"] < target_recall or m["unresolved_rate"] > max_abstention:
                continue
            key = (m["f1"], m["precision"], -m["unresolved_rate"], high, low)
            if best is None or key > best[0]:
                best = (key, {"low": float(low), "high": float(high), "validation": m})
    return None if best is None else best[1]


def pair_ranking(rows, scores, decisions):
    pairs = defaultdict(dict)
    for row, score, dec in zip(rows, scores, decisions):
        key = (row["pair_id"], row["mask"])
        if row["label"] in pairs[key]:
            raise ValueError("duplicate pair member")
        pairs[key][row["label"]] = (float(score), dec)
    ranks, both, ties = [], [], 0
    for pair in pairs.values():
        if set(pair) != {0,1}:
            raise ValueError("incomplete pair")
        s0,d0 = pair[0]
        s1,d1 = pair[1]
        ties += int(s0 == s1)
        ranks.append(1 if s1 > s0 else 0.5 if s1 == s0 else 0)
        both.append(d0 == NOFLAG and d1 == FLAG)
    return {"pairs":len(ranks),"ties":ties,
            "pair_ranking_accuracy":float(np.mean(ranks)) if ranks else None,
            "both_correct_at_frozen_thresholds":float(np.mean(both)) if both else None}


def evaluate_test(rows, scores, thresholds):
    y = np.array([r["label"] for r in rows], dtype=int)
    checker = np.array([r["checker_verdict"] for r in rows])
    d = decision(scores, thresholds["low"], thresholds["high"])
    report = {}
    for name in ["all", *MASKS]:
        sel = np.array([name == "all" or r["mask"] == name for r in rows])
        subset = [r for r,keep in zip(rows,sel) if keep]
        report[name] = {
            "learned": metric_summary(y[sel], d[sel] == FLAG, d[sel] == ABSTAIN, scores[sel]),
            "learned_outcomes": dict(Counter(d[sel])),
            "checker": metric_summary(y[sel], checker[sel] == VIOLATION, checker[sel] == UNKNOWN),
            "checker_outcomes": dict(Counter(checker[sel])),
            "checker_insufficient_evidence": metric_summary(
                y[sel & (checker == UNKNOWN)],
                d[sel & (checker == UNKNOWN)] == FLAG,
                d[sel & (checker == UNKNOWN)] == ABSTAIN,
                scores[sel & (checker == UNKNOWN)]),
            "paired": pair_ranking(subset,scores[sel],d[sel]),
        }
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--val-scores",type=Path,required=True)
    p.add_argument("--test-scores",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    val=read_jsonl(a.data/"val_labels.jsonl")
    test=read_jsonl(a.data/"test_labels.jsonl")
    v=align(val,read_jsonl(a.val_scores))
    # Determine operating point before reading test predictions.
    thresholds=choose_thresholds(val,v)
    result={"target_recall":TARGET_RECALL,"max_abstention":MAX_ABSTENTION,
            "threshold_grid":THRESHOLDS.tolist(),"thresholds":thresholds}
    if thresholds is None:
        result["status"]="no_feasible_validation_thresholds"
    else:
        t=align(test,read_jsonl(a.test_scores))
        result["status"]="evaluated"
        result["test"]=evaluate_test(test,t,thresholds)
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
