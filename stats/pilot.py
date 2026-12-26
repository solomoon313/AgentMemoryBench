"""Two-case, three-arm intervention pilot. Read completed trials only."""

import argparse
import json
import math
import re
from collections import Counter
from itertools import combinations
from pathlib import Path

CASES = ("05a4aef6886b38bb0ce8", "fb793d377fbb72ea")
ARMS = ("original", "removal", "replacement")
BLOCKS = range(1, 11)


def interval(k, alpha=0.05):
    """Invert binomial tails for n=10, including k=0 and k=10."""

    def lower(s):
        if s == 0:
            return 0.0
        low, high = 0.0, 1.0
        for _ in range(55):
            p = (low + high) / 2
            tail = sum(
                math.comb(10, i) * p**i * (1 - p) ** (10 - i) for i in range(s, 11)
            )
            if tail < alpha / 2:
                low = p
            else:
                high = p
        return (low + high) / 2

    return lower(k), 1 - lower(10 - k)


def analyze(rows):
    expected = {(c, g, b) for c in CASES for g in ARMS for b in BLOCKS}
    if (
        len(rows) != 60
        or {(r["case_id"], r["group"], r["block"]) for r in rows} != expected
    ):
        raise ValueError("Require exactly two cases x three arms x ten complete blocks")
    modes = {r["mode"] for r in rows}
    configs = {r["config_sha256"] for r in rows}
    if len(modes) != 1 or not modes <= {"mock", "native"} or len(configs) != 1:
        raise ValueError("Require a single mode and configuration")
    if len({r["trial_id"] for r in rows}) != 60:
        raise ValueError("Duplicate trial ID")
    hashes, by_key, starts = {}, {}, {}
    for i, r in enumerate(sorted(rows, key=lambda x: x["global_order"])):
        c, g, b = r["case_id"], r["group"], r["block"]
        if (r["global_order"], b, r["order"]) != (i + 1, i // 6 + 1, i % 6 // 2 + 1):
            raise ValueError("Invalid block or order")
        if (starts.setdefault(b, c) == c) != (i % 2 == 0):
            raise ValueError("Cases must alternate within block")
        if any(
            not re.fullmatch("[0-9a-f]{64}", r[key])
            for key in ("memory_sha256", "config_sha256")
        ):
            raise ValueError("Malformed digest")
        if hashes.setdefault((c, g), r["memory_sha256"]) != r["memory_sha256"]:
            raise ValueError("Injected memory changed within arm")
        y = r["reward"]
        if (
            type(y) not in (int, float)
            or not math.isfinite(y)
            or r["success"] is not (y == 1)
        ):
            raise ValueError("Invalid reward or success")
        by_key[c, g, b] = r

    cases = {}
    tests = []
    for c in CASES:
        if len({hashes[c, g] for g in ARMS}) != 3:
            raise ValueError("Intervention arms share a memory hash")
        arms, contrasts, bounds = {}, {}, {}
        for g in ARMS:
            trials = [by_key[c, g, b] for b in BLOCKS]
            k = sum(r["success"] for r in trials)
            bounds[g] = interval(k, 0.05 / 6)
            arms[g] = dict(
                n=10,
                successes=k,
                sr=k / 10,
                exact95=interval(k),
                rewards=[r["reward"] for r in trials],
                order_counts=dict(Counter(r["order"] for r in trials)),
                memory_sha256=hashes[c, g],
            )
        for g, h in combinations(ARMS, 2):
            d = [
                by_key[c, g, b]["success"] - by_key[c, h, b]["success"] for b in BLOCKS
            ]
            a, b = d.count(1), d.count(-1)
            m = a + b
            p = min(1.0, 2 * sum(math.comb(m, j) for j in range(min(a, b) + 1)) / 2**m)
            result = dict(
                delta_pp=10 * sum(d),
                wins=a,
                losses=b,
                ties=10 - m,
                block_diffs=d,
                simultaneous95_pp=[
                    100 * (bounds[g][0] - bounds[h][1]),
                    100 * (bounds[g][1] - bounds[h][0]),
                ],
                sign_p=p,
            )
            contrasts[g + "_minus_" + h] = result
            tests.append(result)
        cases[c] = dict(arms=arms, contrasts=contrasts)
    adjusted = 0
    for i, result in enumerate(sorted(tests, key=lambda t: t["sign_p"])):
        adjusted = max(adjusted, min(1.0, (6 - i) * result["sign_p"]))
        result["holm_p"] = adjusted
    return dict(
        mode=modes.pop(),
        config_sha256=configs.pop(),
        cases=cases,
        assumptions="Independent comparable blocks, exchangeable order under sharp null. Mock is software validation only.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.results.read_text(encoding="utf-8-sig").splitlines()
    ]
    print(json.dumps(analyze(rows), indent=2))
