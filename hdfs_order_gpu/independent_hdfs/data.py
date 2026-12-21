"""Construct trace representations from upstream parsed event strings.

Uses an explicit archived block-ID split when supplied, or generates a new
stratified split. Never reruns Drain or infers labels from the trace status.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

PARTITIONS = ("train", "val", "test")
PAD, UNK = 0, 1


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def read_labels(path: Path) -> dict[str, int]:
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            block = row["BlockId"].strip()
            status = row["Label"].strip().lower()
            if not block or block in result or status not in {"normal", "anomaly"}:
                raise ValueError(f"Invalid or duplicate ground-truth record: {block}")
            result[block] = int(status == "anomaly")
    return result


def read_vocabulary(path: Path) -> dict[str, int]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        events = [row["EventId"].strip() for row in csv.DictReader(f)]
    if not events or len(set(events)) != len(events) or any(
        not e.startswith("E") or not e[1:].isdigit() for e in events
    ):
        raise ValueError("Expected unique E<number> event template IDs")
    return {"<PAD>": PAD, "<UNK>": UNK} | {
        event: i + 2 for i, event in enumerate(sorted(events, key=lambda e: int(e[1:])))
    }


def parse_trace(value: str, vocab: dict[str, int]) -> list[int]:
    value = value.strip()
    if not (value.startswith("[") and value.endswith("]")):
        raise ValueError("Expected bracketed Features sequence")
    tokens = [item.strip().strip("'\"") for item in value[1:-1].split(",")]
    if not tokens or any(not token for token in tokens):
        raise ValueError("Empty event sequence or malformed token")
    # Unknowns are retained, not silently dropped. This HDFS archive has none.
    return [vocab.get(token, UNK) for token in tokens]


def make_partitions(ids, labels, seed, manifest=None):
    if manifest is None:
        idx = np.arange(len(ids))
        train, other = train_test_split(idx, test_size=.2, random_state=seed, stratify=labels)
        val, test = train_test_split(other, test_size=.5, random_state=seed, stratify=labels[other])
        return dict(zip(PARTITIONS, (train, val, test), strict=True))
    if set(manifest) != set(PARTITIONS):
        raise ValueError("Manifest must have train, val and test keys")
    by_id = {block: i for i, block in enumerate(ids)}
    flattened = [block for split in PARTITIONS for block in manifest[split]]
    if len(flattened) != len(ids) or len(set(flattened)) != len(ids) or set(flattened) != set(ids):
        raise ValueError("Manifest must partition the source IDs exactly once")
    return {split: np.asarray([by_id[block] for block in manifest[split]], dtype=np.int64)
            for split in PARTITIONS}


def read_inputs(raw: Path, width: int):
    if width <= 0:
        raise ValueError("width must be positive")
    truth = read_labels(raw / "anomaly_label.csv")
    vocab = read_vocabulary(raw / "HDFS.log_templates.csv")
    # Allocate from the label-table size; reject any missing/duplicate trace.
    n = len(truth)
    ids, seen = [], set()
    tokens = np.zeros((n, width), dtype=np.int32)
    classes = np.empty(n, dtype=np.int8)
    lengths = np.empty(n, dtype=np.int32)
    full_counts = np.zeros((n, len(vocab) - 2), dtype=np.int32)
    full_lengths = np.empty(n, dtype=np.int32)
    unknowns = 0
    with (raw / "Event_traces.csv").open(newline="", encoding="utf-8-sig") as f:
        for i, record in enumerate(csv.DictReader(f)):
            block = record["BlockId"].strip()
            if i >= n or block in seen or block not in truth:
                raise ValueError(f"Unexpected/duplicate trace: {block}")
            seq = np.asarray(parse_trace(record["Features"], vocab), dtype=np.int32)
            ids.append(block)
            seen.add(block)
            classes[i] = truth[block]
            full_lengths[i] = len(seq)
            keep = min(width, len(seq))
            lengths[i] = keep
            tokens[i, :keep] = seq[:keep]
            full_counts[i] = np.bincount(seq, minlength=len(vocab))[2:]
            unknowns += int(np.count_nonzero(seq == UNK))
    if seen != set(truth):
        raise ValueError("Trace and ground-truth coverage differ")
    return ids, tokens, classes, lengths, full_counts, full_lengths, vocab, unknowns


def build(raw: Path, out: Path, width=50, seed=42, split_manifest: Path | None = None):
    ids, x, y, length, full, full_len, vocab, unknowns = read_inputs(raw, width)
    manifest = json.loads(split_manifest.read_text()) if split_manifest else None
    splits = make_partitions(ids, y, seed, manifest)
    out.mkdir(parents=True, exist_ok=False)
    summary = {"n_total": len(ids), "max_len": width, "seed": seed,
               "split_source": "archived explicit manifest" if manifest is not None else "new stratified split",
               "input_sha256": {name: digest(raw / name) for name in
                                ("anomaly_label.csv", "HDFS.log_templates.csv", "Event_traces.csv")},
               "n_truncated": int(np.count_nonzero(full_len > width)), "n_unknown": unknowns,
               "total_event_occurrences": int(full_len.sum()), "vocab_size": len(vocab),
               "split_counts": {}}
    for name, idx in splits.items():
        for prefix, array in (("X", x), ("y", y), ("len", length), ("full_counts", full)):
            np.save(out / f"{prefix}_{name}.npy", array[idx], allow_pickle=False)
        summary["split_counts"][name] = {"n": len(idx), "anomaly": int(y[idx].sum())}
    (out / "splits.json").write_text(json.dumps({k: [ids[i] for i in v] for k, v in splits.items()}))
    (out / "vocab.json").write_text(json.dumps(vocab, indent=2) + "\n")
    (out / "metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def compare_arrays(new: Path, archive: Path) -> dict:
    results = {}
    for split in PARTITIONS:
        for prefix in ("X", "y", "len"):
            name = f"{prefix}_{split}.npy"
            a, b = (np.load(folder / name, mmap_mode="r", allow_pickle=False) for folder in (new, archive))
            results[name] = bool(a.dtype == b.dtype and np.array_equal(a, b))
    for name in ("vocab.json", "splits.json"):
        results[name] = json.loads((new / name).read_text()) == json.loads((archive / name).read_text())
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split-manifest", type=Path)
    p.add_argument("--compare-archive", type=Path)
    a = p.parse_args()
    result = build(a.raw, a.out, a.width, a.seed, a.split_manifest)
    if a.compare_archive:
        result["archived_array_comparison"] = compare_arrays(a.out, a.compare_archive)
    print(json.dumps(result, indent=2))
    if a.compare_archive and not all(result["archived_array_comparison"].values()):
        raise SystemExit("Archive comparison failed; see per-artifact results above.")


if __name__ == "__main__":
    main()
