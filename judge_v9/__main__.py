"""Paired V9 evidence protocol check. Preserve V8 results and blind mapping."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

from judge_v8.__main__ import save
from judge_v8.runner import run
from scripts.replay_flip_audit import read, panel
from .judge import Judge
from .native import upgrade

IDS = (
    "05a4aef6886b38bb0ce8",
    "8a5a2f8004c4b2f16b75",
    "d51fa1569f0936f304f6",
    "1f96ca32e5156b49de71",
)


def prepare(args):
    root = args.root / "b012/stage2/streamicl"
    src, cases = panel(root)
    lookup = {(c["stream"], c["source_position"]): c for c in cases}
    first = {}
    for line in (args.first / "first.jsonl").read_bytes().splitlines():
        x = json.loads(line)
        first[x["method"], x["stream"], x["position"]] = x
    old = args.v8 / "streamicl"
    entries = {e["id"]: e for e in read(old / "panel.json")["items"]}
    result = {}
    for cid in IDS:
        data = (old / (cid + ".json")).read_bytes()
        if sha256(data).hexdigest() != entries[cid]["digest"]:
            raise ValueError("V8 input changed")
        original = read(old / "results" / (cid + ".json"))
        if original["digest"] != entries[cid]["digest"]:
            raise ValueError("Unmatched V8 result")
        item = json.loads(data)
        meta = item["meta"]
        upgrade(item, lookup[meta["stream"], meta["position"]], src, root, first)
        j = Judge(item)
        if item["id"] != cid or original["mapping"] != j.mapping:
            raise ValueError("Changed order")
        if cid == IDS[0]:
            side = meta["boundaries"]["B"]
            memories = [e for e in item["case"]["B"]["events"] if e["kind"] == "memory"]
            if (side["items"], side["chars"], len(memories[0]["text"])) != (4, 25357, 4320):
                raise ValueError("Check historical case against the recorded injection")
            print(
                "Audit only: first native unit ends with",
                memories[0]["text"].rstrip().splitlines()[-1],
            )
        path = args.out / (cid + ".json")
        save(path, item)
        result[cid] = dict(
            hash=sha256(path.read_bytes()).hexdigest(),
            target=meta["target"],
            baseline=original["verdict"]["label"],
            boundaries=meta["boundaries"],
        )
        print(
            "READY",
            cid,
            meta["target"],
            {s: (e["fragments"], e["items"], e["chars"]) for s, e in meta["boundaries"].items()},
        )
    save(args.out / "index.json", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "smoke", "report"])
    p.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/replay/fixed"),
    )
    p.add_argument("--v8", type=Path, default=Path("/mnt/workspace/amb-judge-v8"))
    p.add_argument("--first", type=Path)
    p.add_argument("--out", type=Path, default=Path("/mnt/workspace/amb-judge-v91-pilot"))
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--retry-errors", action="store_true")
    args = p.parse_args()
    args.claude = "claude"
    args.effort = "low"
    if args.limit < 1 or args.timeout < 1:
        p.error("positive limits required")
    if any(
        args.out.resolve().is_relative_to(x.resolve())
        for x in [args.v8, args.root, args.first]
        if x
    ):
        p.error("use a separate output directory")
    os.umask(0o077)
    if args.mode != "report":
        import fcntl

        args.out.mkdir(parents=True, exist_ok=True)
        lock = (args.out / "queue.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    index = args.out / "index.json"
    if args.mode == "prepare":
        if not args.first:
            p.error("--first is required")
        if index.exists():
            p.error("Already frozen. Use smoke or a new --out.")
        prepare(args)
        return
    results = args.out / "results"
    if args.mode == "smoke":
        results.mkdir(exist_ok=True)
    remaining = args.limit
    failures = []
    for cid, info in read(index).items():
        dest = results / (cid + ".json")
        prior = read(dest) if dest.exists() else {}
        if prior and prior["digest"] != info["hash"]:
            raise ValueError("Different panel")
        if (
            args.mode == "smoke"
            and remaining
            and (not prior or (args.retry_errors and "error" in prior))
        ):
            data = (args.out / (cid + ".json")).read_bytes()
            if sha256(data).hexdigest() != info["hash"]:
                raise ValueError("V9 input changed")
            if prior:
                from time import time_ns

                save(results / f"{cid}.{time_ns()}.retry", prior)
            prior = run(json.loads(data), args, judge_cls=Judge, variant="v9.1")
            prior["digest"] = info["hash"]
            save(dest, prior)
            remaining -= 1
        if "error" in prior:
            failures.append(cid)
            print("ERROR", cid, prior["error"])
        verdict = prior.get("verdict", {})
        print(
            info["target"],
            cid,
            "V8",
            info["baseline"],
            "V9.1",
            verdict.get("label", "error" if prior else "pending"),
            "seconds",
            prior.get("seconds"),
        )
        if args.mode == "report" and prior:
            print(
                json.dumps(
                    dict(
                        lock=prior["lock"],
                        mapping=prior["mapping"],
                        calls=[(c["tool"], c["seconds"]) for c in prior["calls"]],
                        verdict=verdict,
                        errors=[c["error"] for c in prior["calls"] if c.get("error")],
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
    if failures and args.mode == "smoke":
        raise SystemExit(f"Saved failures: {failures}")


if __name__ == "__main__":
    main()
