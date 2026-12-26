"""Read a frozen E9.4 No Memory panel and export numeric diagnostics to a NEW directory."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

TASKS = dict(
    db="dbbench-std",
    os="os-std",
    kg="kg-std",
    alfworld="alfworld-std",
    webshop="webshop-std",
)
METRICS = ("success", "reward", "actions", "agent_tokens")


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(data):
    streams = read(data / "sources.json")
    accepted = set(read(data / "accepted.json"))
    targets = {
        t["target_id"]: t
        for t in lines(data / "targets.jsonl")
        if t["environment"] in TASKS and t["target_id"] in accepted
    }
    jobs = defaultdict(list)
    for slug, prefix in streams.items():
        seen = {sid: int(i) for i, sid in prefix.items()}
        ends = sorted(seen.values())
        if len(ends) != len(prefix):
            raise ValueError(f"Duplicate source ID in {slug}")
        for tid, t in targets.items():
            ids = t["source_ids"]
            if not 1 <= len(set(ids)) == len(ids) <= 3 or not all(
                s.startswith(TASKS[t["environment"]] + "/") for s in ids
            ):
                raise ValueError(f"Invalid sources for {tid}")
            if not all(s in seen for s in ids):
                continue
            positions = [seen[s] for s in ids]
            marks = [
                20 * k for k in range(1, 6) if max(positions) <= ends[(len(ends) * k + 4) // 5 - 1]
            ]
            jobs[t["environment"]].append(
                dict(
                    stream=slug,
                    target_id=tid,
                    source_ids=ids,
                    positions=positions,
                    marks=marks,
                )
            )
    if {r["target_id"] for rows in jobs.values() for r in rows} != targets.keys():
        raise ValueError("Unbound execution targets")
    return streams, targets, jobs


def metrics(record, cost):
    return dict(
        success=int(record["reward"] == 1),
        reward=record["reward"],
        actions=record.get("actions"),
        agent_tokens=cost.get("agent_tokens"),
    )


def averages(rows):
    return {
        m: mean(r[m] for r in rows) if rows and all(r[m] is not None for r in rows) else None
        for m in METRICS
    }


def summary(rows):
    result = {"n": len(rows)}
    for m in METRICS:
        valid = [r[m] for r in rows if r[m] is not None]
        result[m] = dict(n=len(valid), mean=mean(valid) if valid else None)
    return result


def compare(rows):
    out = {"planned": len(rows), "observed": sum(r["target"] is not None for r in rows)}
    for m in METRICS:
        pairs = [
            (r["source"][m], r["target"][m])
            for r in rows
            if r["target"] is not None and r["source"][m] is not None and r["target"][m] is not None
        ]
        out[m] = dict(n=len(pairs))
        if pairs:
            out[m].update(
                source=mean(s for s, t in pairs),
                target=mean(t for s, t in pairs),
                delta=mean(t - s for s, t in pairs),
            )
    return out


def online(suite, streams):
    records = {}
    hashes = {}
    for slug, prefix in streams.items():
        run = suite / "runs" / slug
        spec = read(run / "manifest.json")
        hashes[slug] = digest(run / "manifest.json")
        if (
            spec["memory"] != "none"
            or slug != f"{spec['task']}/seed-{spec['seed']}/locomo-{spec['history']}"
        ):
            raise ValueError(f"Not matching No Memory stream: {slug}")
        actual = {}
        for r in lines(run / "events.jsonl"):
            if r["kind"] == "session":
                continue
            pos = r["position"]
            sid = r["qa_id"] if r["kind"] == "qa" else f"{r['task']}/{r['index']}"
            if str(pos) in actual:
                raise ValueError(f"Repeated position {slug}/{pos}")
            actual[str(pos)] = sid
            if r["kind"] == "execution":
                records[slug, pos] = metrics(r, r["cost"])
        if actual != prefix:
            raise ValueError(f"Wrong or incomplete source stream: {slug}")
    return records, hashes


def analyze(env, root, jobs, records, streams, hashes, data):
    selected = {(j["stream"], p) for j in jobs for p in j["positions"]}
    pool = {
        (slug, int(p)): sid
        for slug, prefix in streams.items()
        for p, sid in prefix.items()
        if sid.startswith(TASKS[env] + "/")
    }
    sources = [
        dict(
            stream=s,
            position=p,
            source_id=sid,
            selected=(s, p) in selected,
            **records[s, p],
        )
        for (s, p), sid in pool.items()
    ]
    jobs_by_mark = [
        dict(stream=j["stream"], target_id=j["target_id"], sources=j["positions"], mark=m)
        for j in jobs
        for m in j["marks"]
    ]
    plan_path = root / "plan.json"
    if plan_path.exists():
        plan = read(plan_path)
        if (
            plan["method"] != "none"
            or plan["data"] != digest(data / "targets.jsonl")
            or plan["sources"] != digest(data / "sources.json")
            or any(plan["runs"][s]["run_sha256"] != h for s, h in hashes.items())
            or plan["jobs"]
            != sorted(jobs_by_mark, key=lambda j: (j["stream"], j["mark"], j["target_id"]))
        ):
            raise ValueError(f"Mismatch in {plan_path}")
    rows = []
    for j in jobs:
        source = averages([records[j["stream"], p] for p in j["positions"]])
        for mark in j["marks"]:
            path = root / j["stream"] / f"{mark:03d}" / (j["target_id"] + ".json")
            target = None
            if path.exists():
                r = read(path)
                expected = dict(
                    method="none",
                    environment=env,
                    mark=mark,
                    stream=j["stream"],
                    target_id=j["target_id"],
                    source_ids=j["source_ids"],
                    sources=j["positions"],
                )
                if (
                    not plan_path.is_file()
                    or any(r[k] != v for k, v in expected.items())
                    or r["record"]["reward"] != r["reward"]
                    or r["record"]["written"]
                ):
                    raise ValueError(f"Mismatch in {path}")
                target = metrics(r["record"], r["cost"])
            rows.append(
                dict(
                    **j,
                    mark=mark,
                    first=mark == j["marks"][0],
                    source=source,
                    target=target,
                )
            )
    first = [r for r in rows if r["first"]]
    result = dict(
        plan_sha256=digest(plan_path) if plan_path.exists() else None,
        all_sources=summary(sources),
        selected=summary([r for r in sources if r["selected"]]),
        excluded=summary([r for r in sources if not r["selected"]]),
        first=compare(first),
        by_stream={s: compare([r for r in first if r["stream"] == s]) for s in streams},
        by_arity={k: compare([r for r in first if len(r["source_ids"]) == k]) for k in (1, 2, 3)},
        by_mark={m: compare([r for r in rows if r["mark"] == m]) for m in range(20, 101, 20)},
        all_probes=compare(rows),
    )
    return result, sources, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/transfer"))
    p.add_argument(
        "--base",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b"),
    )
    p.add_argument("--suite", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    suite = args.suite or args.base / "online/fixed/b012/stage2"
    if any(args.out.resolve().is_relative_to(d.resolve()) for d in (suite, args.base, args.data)):
        p.error("Choose a new output directory outside the inputs")
    streams, _, jobs = panel(args.data)
    records, hashes = online(suite, streams)
    report = {}
    tables = {}
    for env in TASKS:
        root = args.base / "transfer" / ("e9-os-v2" if env == "os" else "e9") / "runs/none" / env
        report[env], tables[env + "-sources"], tables[env + "-pairs"] = analyze(
            env, root, jobs[env], records, streams, hashes, args.data
        )
        print(env, report[env]["first"], flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        (args.out / (name + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in table), encoding="utf8"
        )
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
