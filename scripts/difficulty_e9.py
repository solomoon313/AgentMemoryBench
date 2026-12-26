"""Offline E9 No Memory difficulty screen. Never ranks missing results as failures."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

from scripts.paired_e9 import digest, panel, read


def summarize(rows, planned):
    n = len(rows)
    hits = sum(r["success"] for r in rows)
    seeds = {r["seed"] for r in rows}
    alerts = sum(r["review"] for r in rows)
    if not n:
        group = "unseen"
    elif alerts:
        group = "review"
    elif n == 1:
        group = "single_pass" if hits else "single_fail"
    elif hits == 0:
        group = "zero_multi_seed" if len(seeds) > 1 else "zero_one_seed"
    elif hits == n:
        group = "all_pass"
    else:
        group = "low_mixed" if hits * 2 < n else "mixed"
    summary = dict(
        group=group,
        planned=planned,
        observed=n,
        missing=planned - n,
        seeds=len(seeds),
        streams=len({r["stream"] for r in rows}),
        successes=hits,
        strict_sr=round(hits / n, 4) if n else None,
        limits=sum(r["status"] == "task limit reached" for r in rows),
        alerts=alerts,
    )
    for field in ("reward", "actions", "output_tokens", "agent_tokens"):
        vals = [r[field] for r in rows if r[field] is not None]
        summary["mean_" + field] = round(mean(vals), 2) if vals else None
    summary["by_seed"] = " ".join(
        f"{s}:" + "".join("S" if r["success"] else "F" for r in rows if r["seed"] == s)
        for s in sorted(seeds)
    )
    return summary


def audit(base, data):
    _, targets, jobs = panel(data)
    hashes = {
        k: digest(data / f"{k}.jsonl" if k == "targets" else data / "sources.json")
        for k in ("targets", "sources")
    }
    observed = defaultdict(list)
    planned = Counter()
    for env, specs in jobs.items():
        root = base / "transfer" / ("e9-os-v2" if env == "os" else "e9") / "runs/none" / env
        index = root / "plan.json"
        todo = sorted(
            [
                dict(target_id=j["target_id"], stream=j["stream"], sources=j["positions"], mark=m)
                for j in specs
                for m in j["marks"]
            ],
            key=lambda j: (j["stream"], j["mark"], j["target_id"]),
        )
        planned.update(j["target_id"] for j in todo)
        if not index.exists():
            print("NO PLAN", env)
            continue
        plan = read(index)
        if (
            plan["method"] != "none"
            or plan["jobs"] != todo
            or plan["data"] != hashes["targets"]
            or plan["sources"] != hashes["sources"]
        ):
            raise ValueError(f"Check frozen inputs and schedule: {index}")
        total = 0
        for j in todo:
            tid = j["target_id"]
            path = root / j["stream"] / f"{j['mark']:03d}" / (tid + ".json")
            if not path.exists():
                continue
            r = read(path)
            rec = r["record"]
            reward = r["reward"]
            seed = int(j["stream"].split("/")[1].split("-")[1])
            expected = dict(
                j, method="none", environment=env, seed=seed, source_ids=targets[tid]["source_ids"]
            )
            if (
                any(r[k] != v for k, v in expected.items())
                or rec["written"]
                or rec["reward"] != reward
                or type(reward) not in (int, float)
                or not 0 <= reward <= 1
                or rec.get("injected_tokens")
            ):
                raise ValueError(f"Unexpected result: {path}")
            status = rec.get("status")
            cost = r["cost"]
            observed[tid].append(
                dict(
                    environment=env,
                    target_id=tid,
                    stream=j["stream"],
                    seed=seed,
                    mark=j["mark"],
                    reward=reward,
                    success=int(reward == 1),
                    actions=rec.get("actions"),
                    status=status,
                    output_tokens=cost.get("agent_output_tokens"),
                    agent_tokens=cost.get("agent_tokens"),
                    review=bool(
                        rec.get("missing_response_steps")
                        or status not in ("completed", "task limit reached", "agent stopped early")
                    ),
                    result=str(path.relative_to(base)),
                )
            )
            total += 1
        print(env, total, "/", len(todo), "probes", flush=True)
    rows = []
    for tid, t in sorted(targets.items()):
        rows.append(
            dict(
                environment=t["environment"],
                target_id=tid,
                category=t.get("category"),
                source_ids=" ".join(t["source_ids"]),
                **summarize(observed[tid], planned[tid]),
            )
        )
    return rows, [r for group in observed.values() for r in group]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("/mnt/workspace/AMB-E9-4/data/transfer"))
    p.add_argument(
        "--base", type=Path, default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b")
    )
    p.add_argument("--out-parent", type=Path, default=Path("/mnt/workspace/amb-ops"))
    a = p.parse_args()
    rows, probes = audit(a.base, a.data)
    out = Path(mkdtemp(prefix="difficulty-e9-", dir=a.out_parent))
    priority = ["zero_multi_seed", "zero_one_seed", "low_mixed"]
    shortlist = sorted(
        (r for r in rows if r["group"] in priority),
        key=lambda r: (priority.index(r["group"]), r["strict_sr"], -r["observed"], r["target_id"]),
    )
    for name, table, columns in [
        ("targets", rows, rows[0]),
        ("candidates", shortlist, rows[0]),
        ("probes", probes, probes[0] if probes else {"target_id": None}),
    ]:
        with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(columns))
            writer.writeheader()
            writer.writerows(table)
    for env in sorted({r["environment"] for r in rows}):
        group = [r for r in rows if r["environment"] == env]
        print(env, len(group), dict(Counter(r["group"] for r in group)))
        print(
            "  candidates",
            " ".join(
                f"{r['target_id']}({r['successes']}/{r['observed']})"
                for r in shortlist
                if r["environment"] == env
            )
            or "-",
        )
    print(
        "Total targets",
        len(rows),
        "planned",
        sum(planned["planned"] for planned in rows),
        "observed",
        len(probes),
        "candidates",
        len(shortlist),
    )
    print("Reports", out)


if __name__ == "__main__":
    main()
