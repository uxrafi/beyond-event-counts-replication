"""Synthetic precedence-policy pilot: generate paired traces, mask evidence and
validate the checker and representation contracts. No external tools are called,
no model is trained, and nothing is written over an existing run.

Events are ordered tokens for a SINGLE request, with exactly one target execution
per complete trace. Approval may be absent/repeated in the checker contract; every
generated challenge pair contains exactly one approved action and one execution.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import platform
import random
from dataclasses import dataclass

REQUEST, APPROVAL, EXECUTION = "REQUEST", "APPROVAL", "EXECUTION"
COMPLIANT, VIOLATION, UNKNOWN = "verified_compliance", "confirmed_violation", "insufficient_evidence"
SEED = 42
SPLITS = ("train", "val", "test")
TEMPLATE_COUNTS = (36, 12, 12)
N_VARIANTS = 32
MASKS = {
    "complete": frozenset(),
    "hide_approval": frozenset({APPROVAL}),
    "hide_execution": frozenset({EXECUTION}),
    "hide_both": frozenset({APPROVAL, EXECUTION}),
    "hide_context": frozenset({"TRACE_NOTE"}),
}
# Factorial scaffold, with reused symbols rather than unique template tokens.
PRE = (
    ("VALIDATE", "LOAD_CONTEXT"),
    ("LOAD_CONTEXT", "VALIDATE"),
    ("VALIDATE", "LOOKUP"),
    ("LOOKUP", "VALIDATE"),
    ("LOAD_CONTEXT", "LOOKUP"),
)
MID = (
    ("PLAN", "CHECK"),
    ("CHECK", "PLAN"),
    ("PLAN", "FETCH"),
    ("FETCH", "CHECK"),
)
POST = (
    ("RECORD", "CLOSE"),
    ("NOTIFY", "CLOSE"),
    ("RECORD", "NOTIFY", "CLOSE"),
)
OPTIONAL = (
    ("CACHE_LOOKUP",),
    ("RETRY_READ", "RETRY_READ"),
    ("DIAGNOSTIC",),
    ("STATUS_UPDATE",),
    ("AUDIT_NOTE", "AUDIT_NOTE"),
)


@dataclass(frozen=True)
class Coverage:
    approval_complete: bool
    execution_complete: bool


def oracle(events: tuple[str, ...]) -> int:
    """Ground-truth label from a full run, independent of the visible checker."""
    if not events or events[0] != REQUEST or events.count(REQUEST) != 1:
        raise ValueError("single request must begin a run")
    if events.count(EXECUTION) != 1:
        raise ValueError("expected exactly one execution")
    # Any valid same-request approval must occur before execution.
    return int(APPROVAL not in events[:events.index(EXECUTION)])


def check_policy(events: tuple[str, ...], coverage: Coverage) -> str:
    """Evidence-only verdict under the documented one-execution contract.

    Order is reliable for visible events; omitted events leave no position/time
    metadata. If the approval stream is incomplete, an earlier approval could
    be hidden. A visible approval before the unique execution proves compliance.
    A complete execution stream with no execution contradicts the pilot contract
    and is rejected, not labeled compliant or violating.
    """
    if not events or events[0] != REQUEST or events.count(REQUEST) != 1:
        raise ValueError("request anchor missing or repeated")
    n_exec = events.count(EXECUTION)
    if n_exec > 1 or (n_exec == 0 and coverage.execution_complete):
        raise ValueError("inconsistent execution evidence")
    if n_exec:
        if APPROVAL in events[:events.index(EXECUTION)]:
            return COMPLIANT
        return VIOLATION if coverage.approval_complete else UNKNOWN
    # Execution is known to have occurred once, but its position is unobserved.
    if coverage.approval_complete and APPROVAL not in events:
        return VIOLATION
    return UNKNOWN


def exhaustive_verdict(events: tuple[str, ...], coverage: Coverage) -> str:
    """Independent small possible-world oracle used ONLY for checker tests.

    One hypothetical additional approval suffices to witness the compliant
    possibility; zero suffices for the violating possibility. A missing
    execution is inserted at every position after REQUEST. Neither labels nor
    generator/template identifiers are used.
    """
    if not events or events[0] != REQUEST or events.count(REQUEST) != 1:
        raise ValueError("invalid request anchor")
    if events.count(EXECUTION) > 1 or (
        coverage.execution_complete and EXECUTION not in events
    ):
        raise ValueError("inconsistent execution evidence")
    candidates = [events] if EXECUTION in events else [
        events[:i] + (EXECUTION,) + events[i:] for i in range(1, len(events)+1)
    ]
    outcomes = set()
    for candidate in candidates:
        outcomes.add(oracle(candidate))
        if not coverage.approval_complete:
            for i in range(1, len(candidate)+1):
                outcomes.add(oracle(candidate[:i] + (APPROVAL,) + candidate[i:]))
    return COMPLIANT if outcomes == {0} else VIOLATION if outcomes == {1} else UNKNOWN


def templates(seed: int = SEED):
    """60 unique factorized skeletons, split at the template level."""
    skeletons = list(itertools.product(PRE, MID, POST))
    order = list(range(len(skeletons)))
    random.Random(seed).shuffle(order)
    mapping = {}
    start = 0
    for split, n in zip(SPLITS, TEMPLATE_COUNTS):
        mapping.update({i: split for i in order[start:start+n]})
        start += n
    assert len(mapping) == len(skeletons) == sum(TEMPLATE_COUNTS)
    return [(f"t{i:02d}", mapping[i], skeleton)
            for i, skeleton in enumerate(skeletons)]


def challenge_pair(skeleton, variant: int):
    """Paired interventions swap only APPROVAL and EXECUTION positions.

    Five independent binary optional blocks produce 32 distinct variants.
    Variant and template choices cannot depend on the label.
    """
    if not 0 <= variant < N_VARIANTS:
        raise ValueError("variant outside design")
    a, b, c = skeleton
    optional = [OPTIONAL[i] if variant & (1 << i) else () for i in range(5)]
    prefix = (REQUEST,) + a + optional[0] + optional[1]
    between = ("TRACE_NOTE",) + b + optional[2] + optional[3]
    suffix = optional[4] + c
    return (prefix + (APPROVAL,) + between + (EXECUTION,) + suffix,
            prefix + (EXECUTION,) + between + (APPROVAL,) + suffix)


def make_view(events: tuple[str, ...], mask: str):
    hidden = MASKS[mask]
    # Coverage indicates which policy streams are complete, not which actions
    # actually happened. Neither original offsets nor hidden events are exposed.
    coverage = Coverage(APPROVAL not in hidden, EXECUTION not in hidden)
    return tuple(e for e in events if e not in hidden), coverage


def model_tokens(events: tuple[str, ...], coverage: Coverage):
    """The entire common model input: coverage + visible event tokens only.

    The count baseline takes the multiset of these tokens; the sequence model
    takes their order. IDs, mask labels, oracle labels and hidden events are not
    part of this representation.
    """
    return (
        "A_COVERAGE_FULL" if coverage.approval_complete else "A_COVERAGE_PARTIAL",
        "E_COVERAGE_FULL" if coverage.execution_complete else "E_COVERAGE_PARTIAL",
    ) + events


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def generate(out: Path, seed: int = SEED):
    """Produce ground truth and separate model inputs/labels; run full controls."""
    out.mkdir(parents=True, exist_ok=False)
    per_split = {s: defaultdict(list) for s in SPLITS}
    seen_full = set()
    seen_ids = set()
    summary = {}
    for split in SPLITS:
        summary[split] = {
            "templates": 0, "pairs": 0, "unique_executions": 0, "views": 0,
            "same_count_pairs_by_mask": Counter(),
            "identical_ordered_pairs_by_mask": Counter(),
            "checker_by_mask_and_label": defaultdict(Counter),
        }
    for tid, split, skeleton in templates(seed):
        s = summary[split]
        s["templates"] += 1
        for variant in range(N_VARIANTS):
            pair_id = f"{tid}-v{variant:02d}"
            pair = challenge_pair(skeleton, variant)
            assert Counter(pair[0]) == Counter(pair[1])
            assert (oracle(pair[0]), oracle(pair[1])) == (0, 1)
            s["pairs"] += 1
            pair_views = {}
            # The non-semantic member tag is assigned by a separate seeded
            # stream, so even a mistaken use of the ID suffix does not encode y.
            id_rng = random.Random(f"{seed}:{pair_id}:member")
            tags = ["a", "b"]
            id_rng.shuffle(tags)
            for tag, events in zip(tags, pair):
                y = oracle(events)
                eid = f"{pair_id}-{tag}"
                assert eid not in seen_ids and events not in seen_full
                seen_ids.add(eid)
                seen_full.add(events)
                s["unique_executions"] += 1
                per_split[split]["ground_truth"].append({
                    "execution_id": eid, "template_id": tid, "pair_id": pair_id,
                    "events": events, "label": y,
                })
                for mask in MASKS:
                    visible, coverage = make_view(events, mask)
                    view_id = f"{eid}:{mask}"
                    verdict = check_policy(visible, coverage)
                    assert verdict == exhaustive_verdict(visible, coverage)
                    assert not (y == 0 and verdict == VIOLATION)
                    assert not (y == 1 and verdict == COMPLIANT)
                    # Our controlled masks imply these exact outcomes. These
                    # are correctness checks against the generator, not results
                    # on independently collected logs.
                    expected = (COMPLIANT if y == 0 else VIOLATION) if mask in (
                        "complete", "hide_context") else UNKNOWN
                    assert verdict == expected
                    features = model_tokens(visible, coverage)
                    pair_views.setdefault(mask, []).append(features)
                    per_split[split]["inputs"].append({
                        "view_id": view_id, "tokens": features,
                    })
                    per_split[split]["labels"].append({
                        "view_id": view_id, "template_id": tid, "pair_id": pair_id,
                        "execution_id": eid, "mask": mask, "label": y,
                        "checker_verdict": verdict,
                    })
                    s["views"] += 1
                    s["checker_by_mask_and_label"][mask][f"y{y}:{verdict}"] += 1
            for mask, (f0, f1) in pair_views.items():
                assert Counter(f0) == Counter(f1)
                s["same_count_pairs_by_mask"][mask] += 1
                if f0 == f1:
                    s["identical_ordered_pairs_by_mask"][mask] += 1
    # Split coverage and exact complete-trace nonoverlap; mask collisions may
    # intentionally occur and are recorded for review, not treated as leakage.
    token_sets = {s: {tok for r in per_split[s]["inputs"] for tok in r["tokens"]}
                  for s in SPLITS}
    if any(token_sets[s] - token_sets["train"] for s in ("val", "test")):
        raise AssertionError("held-out split contains unseen token type")
    complete_sets = {s: {tuple(r["events"]) for r in per_split[s]["ground_truth"]}
                     for s in SPLITS}
    assert all(not (complete_sets[a] & complete_sets[b])
               for a, b in itertools.combinations(SPLITS, 2))
    assert all(not ({r["template_id"] for r in per_split[a]["ground_truth"]} &
                    {r["template_id"] for r in per_split[b]["ground_truth"]})
               for a,b in itertools.combinations(SPLITS, 2))
    hashes = {}
    for split in SPLITS:
        for kind, rows in per_split[split].items():
            # No alternating label pattern in exported row order.
            random.Random(f"{seed}:{split}:{kind}").shuffle(rows)
            path = out / f"{split}_{kind}.jsonl"
            write_jsonl(path, rows)
            hashes[path.name] = sha256(path)
    manifest = {
        "status": "generated_and_contract_validated_not_model_evaluation",
        "seed": seed, "python": platform.python_version(),
        "policy": "single request; exactly one target execution; at least one prior valid approval",
        "scope": "synthetic event strings; no real agent, tool or banking telemetry",
        "template_split": dict(zip(SPLITS, TEMPLATE_COUNTS)),
        "variants_per_template": N_VARIANTS,
        "masks": {k: sorted(v) for k,v in MASKS.items()},
        "feature_contract": "two coverage tokens plus visible ordered event tokens; metadata excluded",
        "split_summary": summary,
        "unique_complete_traces": len(seen_full),
        "train_vocabulary": sorted(token_sets["train"]),
        "sha256": hashes,
        "limitations": [
            "balanced paired challenge, not a production prevalence sample",
            "generator scaffold may provide proxies for a hidden policy event",
            "checker agreement is a construction/implementation control, not independent empirical validation",
            "no learned model training or performance evaluation performed",
        ],
    }
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    m = generate(args.out, args.seed)
    print(json.dumps({k:m[k] for k in ("status","unique_complete_traces","split_summary")},indent=2))
