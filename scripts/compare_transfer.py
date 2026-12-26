"""Compare completed E9 results only on shared stream, target, snapshot cells."""

import argparse
import json
from pathlib import Path
from collections import defaultdict
from statistics import mean, variance
from scripts.replay import save


def read(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    if not json.loads((folder / "summary.json").read_bytes())["complete"]:
        raise ValueError(f"Partial panel at {folder}")
    rows = list(map(json.loads, (folder / "cases.jsonl").read_bytes().splitlines()))
    cells = {(r["stream"], r["target_id"], r["mark"]): r for r in rows}
    if len(rows) != len(cells) or set(cells) != {
        (r["stream"], r["target_id"], r["mark"]) for r in plan["jobs"]
    }:
        raise ValueError(f"Missing or duplicated observations at {folder}")
    return plan, cells


def compare(method, control):
    a, x = read(method)
    b, y = read(control)
    for k in ("sources", "model", "data", "judge", "images"):
        if a[k] != b[k]:
            raise ValueError(f"Different {k}")
    for env in a["adapters"].keys() & b["adapters"].keys():
        if a["adapters"][env] != b["adapters"][env]:
            raise ValueError(f"Different {env} adapter")
    matched = sorted(x.keys() & y.keys())
    if not matched:
        raise ValueError("No matched probes")
    groups = defaultdict(lambda: defaultdict(list))
    for k in matched:
        m = x[k]
        for domain in {m["kind"], m["environment"]}:
            groups[domain, m["mark"]][m["seed"], m["history"]].append(
                int(m["reward"] == 1) - int(y[k]["reward"] == 1)
            )
    result = []
    for (domain, mark), streams in sorted(groups.items()):
        seeds = defaultdict(list)
        for (seed, _), values in streams.items():
            seeds[seed].append(mean(values))
        delta = {s: mean(v) for s, v in seeds.items()}
        result.append(
            dict(
                domain=domain,
                mark=mark,
                n=sum(map(len, streams.values())),
                by_seed=delta,
                mean=mean(delta.values()),
                variance=variance(delta.values()) if len(delta) > 1 else None,
            )
        )
    return dict(
        method=a["method"],
        control=b["method"],
        matched=len(matched),
        method_only=len(x) - len(matched),
        control_only=len(y) - len(matched),
        success_delta=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("method", "control", "output"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    report = compare(args.method, args.control)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    print(report["matched"], "paired probes", args.output)
