"""Compare two completed stage3 CSVs after undoing independent A/B permutations."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def load(folder):
    key = {r["token"]: r for r in json.loads((folder / "PRIVATE.json").read_text(encoding="utf8"))}
    with (folder / "stage3" / "form.csv").open(encoding="utf-8-sig", newline="") as f:
        results = {}
        for row in csv.DictReader(f):
            original = key[row["token"]]
            label, side = row["label"], row["side"]
            if label not in ("supported", "independent", "uncertain", "invalid"):
                raise ValueError(f"Unfilled or unknown label in {row['token']}")
            if side not in (("A", "B", "both") if label == "supported" else ("-",)):
                raise ValueError(f"Invalid side in {row['token']}")
            results[original["id"]] = (label, original["displayed_to_original"].get(side, side))
    if len(results) != len(key):
        raise ValueError("Missing or duplicate items")
    return results


def compare(a, b):
    if not a or a.keys() != b.keys():
        raise ValueError("Use identical, nonempty panels")
    pairs = [(a[k], b[k]) for k in a]
    valid = [(x, y) for x, y in pairs if "invalid" not in (x[0], y[0])]
    labels = Counter((x[0], y[0]) for x, y in valid)
    n = len(valid)
    same = sum(v for (left_label, r), v in labels.items() if left_label == r)
    left, right = (Counter(p[j][0] for p in valid) for j in (0, 1))
    expected = sum(left[k] * right[k] for k in left)
    both = [(x, y) for x, y in valid if x[0] == y[0] == "supported"]
    return dict(
        total=len(pairs),
        valid_both=n,
        invalid_either=len(pairs) - n,
        confusion={f"{x}/{y}": c for (x, y), c in labels.items()},
        label_agreement=same / n if n else None,
        kappa=(same * n - expected) / (n * n - expected) if n * n != expected else None,
        both_supported=len(both),
        same_side=sum(x == y for x, y in both),
        full_matches=sum(x == y for x, y in valid),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(load(args.left), load(args.right)), indent=2))
