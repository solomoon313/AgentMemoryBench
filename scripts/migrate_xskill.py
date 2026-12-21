"""Copy only audited v10 prefixes into a plan-only v11 Stage 1. Never edit v10."""

import json
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from agentmemorybench.memories.xskill.memory import LIMITS
from agentmemorybench.snapshots import Snapshots, digest, slot

OLD = "xskill-native-online-v10"
PROTOCOL = "xskill-native-online-v11"


def read(path):
    return json.loads(path.read_bytes())


def audit(run, count):
    # Compare against the catalog visible BEFORE this event, never the final catalog.
    published = set()
    for i in range(count):
        prefix = run / "xskill" / f"traj_{i:06}"
        meta = read(prefix.with_suffix(".json"))
        for call in meta["skill_calls"]:
            if call["body_seen"] and call["name"] not in published:
                return i, f"external skill body: {call['name']}"
        published.update(read(prefix.with_suffix(".update.json"))["published"])
    return count, "clean"


def migrate_run(old, new):
    marker = new / "reuse.json"
    if marker.exists():
        return read(marker)
    spec = read(old / "manifest.json")
    options = spec["xskill"]
    if options["protocol"] != OLD or any(
        options[key] != LIMITS for key in ("tool_call_limit", "llm_call_limit")
    ):
        raise ValueError(f"Unexpected v10 settings: {old}")
    checkpoints = old / "checkpoints"
    files = defaultdict(list)
    for p in checkpoints.glob("*.json"):
        files[p.name.split(".")[0]].append(p)
    count = sum(p.name.endswith(".done.json") for group in files.values() for p in group)
    end, reason = audit(old, count)
    snapshots = Snapshots(old)
    states = {}
    for point in snapshots.data["points"].values():
        if point["completed"] <= end:
            path = old / point["source"]
            if digest(path) != point["sha256"]:
                raise ValueError(f"Snapshot checksum mismatch: {path}")
            states[point["completed"]] = path
    for path in (old / "xskill").glob("slot-*.zip"):
        with ZipFile(path) as z:
            n = int(z.read("completed"))
        if n <= end:
            states.setdefault(n, path)
    keep = max(states, default=0)
    print(old, "committed", count, "clean", end, "reuse", keep, reason, flush=True)
    new.mkdir(parents=True, exist_ok=True)
    if list(new.glob("run-*.log")):
        raise ValueError(f"Destination already launched: {new}")

    def copy(rel):
        (new / rel).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(old / rel, new / rel)

    options.update(protocol=PROTOCOL, tool_call_limit=LIMITS, llm_call_limit=LIMITS)
    (new / "manifest.json").write_text(
        json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf8"
    )
    if keep:
        (new / "xskill").mkdir(exist_ok=True)
        shutil.copyfile(states[keep], new / slot("xskill", keep))
        with ZipFile(new / slot("xskill", keep)) as z:
            if int(z.read("completed")) != keep or z.testzip():
                raise ValueError(f"Invalid state at {keep}: {old}")
    targets = 0
    for i in range(keep + 1):
        for p in files[f"{i:06}"]:
            if i == keep and not p.name.endswith((".ready.json", ".answer.json")):
                continue
            copy(p.relative_to(old))
        suffix = "done" if i < keep else "ready"
        cp = checkpoints / f"{i:06}.{suffix}.json"
        if i == keep and not cp.exists():
            cp = checkpoints / f"{i:06}.answer.json"
            if not cp.exists():
                continue
        record = read(cp)["record"]
        if record["position"] != i:
            raise ValueError(f"Bad position {cp}")
        targets += int(i < keep and record["kind"] != "session")
        if record.get("trace"):
            trace = Path(record["trace"])
            copy(trace)
            if (old / trace.with_suffix(".jsonl")).exists():
                copy(trace.with_suffix(".jsonl"))
    for p in (old / "xskill").glob("traj_*"):
        if int(p.name[5:11]) < keep:
            copy(p.relative_to(old))
    series = Snapshots(new)
    for mark, (_, n) in series.ends.items():
        if n <= keep:
            src = snapshots.data["points"][mark]
            copy(Path(src["source"]))
            series.data["points"][mark] = src
    if series.data["points"]:
        series.path.write_text(json.dumps(series.data, indent=2), encoding="utf8")
        for n in [p["completed"] for p in series.data["points"].values()]:
            series.record({"record": {"position": n - 1}}, verify=True)
    if keep == len(spec["events"]) and (old / "cost.json").is_file():
        for name in ("events.jsonl", "scored.jsonl", "predictions.jsonl", "cost.json"):
            copy(name)
    result = dict(
        source=str(old),
        protocol=OLD,
        committed=count,
        clean=end,
        reused=keep,
        reused_targets=targets,
        reason=reason,
    )
    marker.write_text(json.dumps(result, indent=2))
    return result


def main(base):
    old = base / "xskill-v10/stage1"
    new = base / "xskill-v11/stage1"
    marker = new / "migration.json"
    if marker.exists():
        print("Already audited", marker)
        return
    source = read(old / "batch.json")
    dest = read(new / "batch.json")
    settings = dict(source["settings"], xskill_protocol=PROTOCOL)
    if (
        source["settings"]["xskill_protocol"] != OLD
        or settings != dest["settings"]
        or source["streams"] != dest["streams"]
    ):
        raise ValueError("Stage 1 settings or streams differ beyond the learning view")
    jobs = []
    for slug in source["streams"]:
        for name in ("manifest.json", "questions.jsonl"):
            rel = Path("plans") / slug / name
            if digest(old / rel) != digest(new / rel):
                raise ValueError(f"Changed frozen plan: {rel}")
        run = Path("runs/xskill") / slug
        if (old / run / "manifest.json").is_file():
            jobs.append((old / run, new / run))
    if not jobs:
        raise ValueError("No v10 runs to audit")
    shutil.copyfile(old / "protocol.json", new / "protocol.json")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda pair: migrate_run(*pair), jobs))
    marker.write_text(json.dumps(results, indent=2))
    print(
        "PASS audited",
        len(results),
        "streams; reused targets",
        sum(x["reused_targets"] for x in results),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
