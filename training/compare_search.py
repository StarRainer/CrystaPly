"""Compare matched search decisions from two completed reanalysis files."""

import argparse
import json
import math
from pathlib import Path

from .annotations import load
from .targets import Proof


def distance(left, right):
    """Total variation on raw visits, independent of proof-corrected labels."""
    if set(left.actions) != set(right.actions) or left.budget != right.budget:
        raise ValueError("Unmatched legal actions or simulation budgets")
    a, b = sum(left.visits), sum(right.visits)
    counts = dict(zip(right.actions, right.visits, strict=True))
    return 0.5 * sum(
        abs(n / a - counts[action] / b)
        for action, n in zip(left.actions, left.visits, strict=True)
    )


def compare_search(baseline, candidate):
    info, before = load(baseline)
    other, after = load(candidate)
    for field in ("game", "dataset_id", "model_id", "factor"):
        if not info.get(field) or info[field] != other.get(field):
            raise ValueError(f"Mismatched {field}")
    if before.keys() != after.keys():
        raise ValueError("Unmatched decision keys")
    changes, distances = [], []
    gained = lost = choices = differences = 0
    max_value = 0
    for key, left in before.items():
        right = after[key]
        delta = distance(left, right)
        distances.append(delta)
        choices += left.best != right.best
        max_value = max(max_value, abs(left.value - right.value))
        differences += (
            left.actions != right.actions
            or left.visits != right.visits
            or left.value != right.value
            or left.proof != right.proof
            or left.best != right.best
        )
        if left.proof != right.proof:
            if Proof.UNKNOWN not in (left.proof, right.proof):
                raise ValueError(f"Conflicting proofs at {key}")
            gained += left.proof == Proof.UNKNOWN
            lost += right.proof == Proof.UNKNOWN
            changes.append((key, left.proof, right.proof))
    n = len(before)
    distances.sort()
    return dict(
        game=info["game"],
        decisions=n,
        different=differences,
        choice_fraction=choices / n,
        mean_tv=math.fsum(distances) / n,
        p95_tv=distances[math.ceil(n * 0.95) - 1],
        max_tv=distances[-1],
        max_value_error=max_value,
        gained=gained,
        lost=lost,
        proof_coverage_delta=(gained - lost) / n,
        proof_changes=changes,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--exact", action="store_true", help="require identical search evidence"
    )
    args = parser.parse_args()
    report = compare_search(args.baseline, args.candidate)
    print(json.dumps(report))
    if args.exact and report["different"]:
        raise SystemExit("Search evidence differs")
