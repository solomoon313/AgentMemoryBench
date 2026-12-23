"""Read-only paired B0 rerun audit. No inference, no synthetic checkpoints."""

import argparse
import json
from collections import Counter
from pathlib import Path


def records(run):
    spec = json.loads((run / "manifest.json").read_bytes())
    if spec["memory"] != "none" or not (run / "cost.json").exists():
        raise ValueError(f"Expected completed B0: {run}")
    with (run / "events.jsonl").open(encoding="utf8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    if len(data) != len(spec["events"]):
        raise ValueError(f"Incomplete events: {run}")
    return spec, data


def compare(root):
    pools = {
        "dbbench-std": "db",
        "os-std": "os",
        "kg-std": "kg",
        "alfworld-std": "alfworld",
        "webshop-std": "webshop",
    }
    flips = Counter()
    for seed in (1, 2, 3):
        for h in (2, 6):
            slug = f"seed-{seed}/locomo-{h}"
            spec, rows = records(root / "stage2/runs/balanced-5" / slug)
            refs = {}
            for domain in pools.values():
                old, data = records(root / "stage1/runs" / domain / slug)
                if any(
                    old.get(k) != spec.get(k)
                    for k in ("model", "effort", "judge_model", "history", "seed")
                ):
                    raise ValueError(f"Settings differ: {slug}")
                refs[domain] = data
            for pos, r in enumerate(rows):
                k = r["kind"]
                if k == "session":
                    continue
                # Fixed DB branch gives one QA comparison per target, without fivefold replication.
                d = "db" if k == "qa" else pools[r["task"]]
                prior = refs[d][pos]
                fields = (
                    ("kind", "position", "qa_id")
                    if k == "qa"
                    else ("kind", "position", "task", "index")
                )
                if any(prior[key] != r[key] for key in fields):
                    raise ValueError(f"Unmatched: {d}/{slug} {pos}")
                if prior.get("trace") and prior["trace"] == r.get("trace"):
                    raise ValueError(f"Possible reused trace: {d}/{slug} {pos}")
                if prior["reward"] not in (0, 1) or r["reward"] not in (0, 1):
                    raise ValueError("Expected binary scores")
                flips[k, int(prior["reward"]), int(r["reward"])] += 1
    return flips


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    result = compare(parser.parse_args().root)
    for k in ("qa", "execution"):
        a, b, c, d = [result[k, i, j] for i, j in ((0, 0), (0, 1), (1, 0), (1, 1))]
        n = a + b + c + d
        print(k, "n", n, "00", a, "01", b, "10", c, "11", d, "disagreement", f"{(b + c) / n:.2%}")
