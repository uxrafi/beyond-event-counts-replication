"""Summarize only complete new-code runs; paired t intervals measure seed variation."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

METRICS = ("precision", "recall", "f1", "roc_auc", "ap")
CONDITIONS = ("C1", "C2", "C3")


def summarize(root: Path):
    protocol = json.loads((root / "protocol.json").read_text())
    if not (root / "COMPLETE").is_file():
        raise ValueError("Incomplete experiment; refuse to summarize partial runs")
    seeds = protocol["seeds"]
    records = []
    for seed in seeds:
        folder = root / f"seed_{seed}"
        if not (folder / "COMPLETE").is_file():
            raise ValueError(f"Seed {seed} not complete")
        m = json.loads((folder / "metrics.json").read_text())
        if set(m) != set(CONDITIONS) or m["C1"]["checkpoint_sha256"] != m["C2"]["checkpoint_sha256"]:
            raise ValueError(f"Invalid conditions/checkpoint linkage for seed {seed}")
        records.append(m)
    means, comparisons = {}, {}
    for condition in CONDITIONS:
        means[condition] = {key: float(np.mean([m[condition][key] for m in records])) for key in METRICS}
    for other in ("C3", "C2"):
        comparisons[f"C1_minus_{other}"] = {}
        for key in ("f1", "ap"):
            delta = np.array([m["C1"][key] - m[other][key] for m in records])
            mean = float(np.mean(delta))
            interval = None
            if len(seeds) > 1:
                margin = float(t.ppf(.975, len(seeds)-1) * delta.std(ddof=1) / np.sqrt(len(seeds)))
                interval = [mean-margin, mean+margin]
            comparisons[f"C1_minus_{other}"][key] = {"mean": mean, "seed_differences": delta.tolist(),
                                                     "paired_95pct_t_interval": interval}
    return {"seeds": seeds, "full_hyperparameter_protocol": protocol["full_hyperparameter_protocol"],
            "note": "New implementation only. Intervals characterize seed variation on a fixed split.",
            "means": means, "comparisons": comparisons}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(summarize(a.run), indent=2))
