"""Fixed-panel development and holdout runs for paired MCP attribution."""

import argparse
import json
import os
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from time import time_ns

from judge_v8.__main__ import save
from judge_v8.runner import run
from judge_v9.verified import upgrade
from scripts.replay_flip_audit import panel, read, write_csv
from .judge import PROTOCOLS, display
from .receipts import add_result_hashes, audit_receipts


def audit(row, trace, session):
    add_result_hashes(row, session)
    row["receipt_audit"] = audit_receipts(row, trace)
    if "verdict" in row:
        v = row["verdict"]
        key = v.get("memory_id")
        if key:
            (unit,) = (u for u in session.judge.events.values() if u["id"] == key)
            v["unit_sha256"] = sha256(unit["text"].encode()).hexdigest()
            if "offset" in unit:
                v["unit_span"] = [unit["offset"], unit["offset"] + len(unit["text"])]
        if not row["receipt_audit"]["ok"]:
            row["unverified_verdict"] = row.pop("verdict")
            row["error"] = "Receipt review: " + row["receipt_audit"]["reason"]


def source(root, m):
    group = (
        "b012"
        if m in ("streamicl", "chunk-rag")
        else "baselines"
        if m == "recent-context"
        else "memory-Qwen3.5-9B"
    )
    return root / group / "stage2" / m


def prepare(args):
    first = {}
    for line in (args.first / "first.jsonl").read_bytes().splitlines():
        x = json.loads(line)
        first[x["method"], x["stream"], x["position"]] = x
    selected = {}
    if args.sample:
        selection = read(args.sample)
        for e in selection["selected"]:
            if e["target"] in selection["excluded_targets"]:
                raise ValueError("Holdout overlaps development target")
            selected[e["id"]] = e
        if len(selected) != len(selection["selected"]) or not selected:
            raise ValueError("Invalid sample")
    else:
        (v7,) = (
            json.loads(line)
            for line in args.v7.read_bytes().splitlines()
            if json.loads(line)["id"] == "fb793d377fbb72ea"
        )
        meta = v7["meta"]
        if (meta["target"], meta["method"], meta["before"], meta["after"]) != (
            "conv-41#q0066",
            "mem0",
            "First",
            "M40",
        ):
            raise ValueError("Wrong development panel")
        selected["05a4aef6886b38bb0ce8"] = dict(method="streamicl", target="alfworld-std/82")
        for e in read(args.v8 / "mem0" / "panel.json")["items"]:
            x = read(args.v8 / "mem0" / (e["id"] + ".json"))["meta"]
            if all(
                x[k] == meta[k]
                for k in ("method", "target", "stream", "position", "before", "after", "rewards")
            ):
                selected[e["id"]] = dict(method="mem0", target=x["target"])
        if len(selected) != 2:
            raise ValueError("Missing or ambiguous Maria case")
    data = []
    for m in sorted({e["method"] for e in selected.values()}):
        folder = args.v8 / m
        root = source(args.root, m)
        src, cases = panel(root)
        lookup = {(x["stream"], x["source_position"]): x for x in cases}
        for entry in read(folder / "panel.json")["items"]:
            cid = entry["id"]
            if cid not in selected:
                continue
            raw = (folder / (cid + ".json")).read_bytes()
            if (
                sha256(raw).hexdigest() != entry["digest"]
                or selected[cid].get("digest", entry["digest"]) != entry["digest"]
            ):
                raise ValueError("Frozen panel mismatch")
            item = json.loads(raw)
            meta = item["meta"]
            if (item["id"], meta["method"], meta["target"]) != (
                cid,
                selected[cid]["method"],
                selected[cid]["target"],
            ):
                raise ValueError("Case drift")
            review = entry["review"]
            row = dict(
                id=cid,
                method=m,
                target=meta["target"],
                kind=meta["kind"],
                direction=meta["direction"],
                before=meta["before"],
                after=meta["after"],
                review=review,
                v8_digest=entry["digest"],
            )
            if not review:
                try:
                    upgrade(item, lookup[meta["stream"], meta["position"]], src, root, first)
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    row["review"] = (
                        str(exc)[:120] if type(exc) is ValueError else type(exc).__name__
                    )
            if not row["review"]:
                for cls in PROTOCOLS.values():
                    cls(display(item))
                path = args.out / (cid + ".json")
                save(path, item)
                row["digest"] = sha256(path.read_bytes()).hexdigest()
            data.append(row)
            print("PREP", m, cid, row["review"] or "ready")
    if set(selected) != {r["id"] for r in data}:
        raise ValueError("Selected IDs missing")
    save(
        args.out / "index.json", dict(split="holdout" if args.sample else "development", items=data)
    )


def report(out, index):
    rows = []
    for variant in PROTOCOLS:
        for order in ("base", "swap", "repeat"):
            group = []
            for entry in index["items"]:
                path = out / variant / order / (entry["id"] + ".json")
                r = read(path) if path.exists() else {}
                if r and r["digest"] != entry["digest"]:
                    raise ValueError("Panel changed")
                v = r.get("verdict", {})
                state = (
                    "review"
                    if entry["review"]
                    else "error"
                    if r.get("error")
                    else v.get("label", "pending")
                )
                group.append(
                    dict(
                        id=entry["id"],
                        method=entry["method"],
                        kind=entry["kind"],
                        split=index["split"],
                        variant=variant,
                        order=order,
                        direction=entry["direction"],
                        state=state,
                        side=v.get("side"),
                        memory_id=v.get("memory_id"),
                        unit_sha256=v.get("unit_sha256"),
                        mechanism=v.get("mechanism"),
                        calls=len(r.get("calls", [])),
                        seconds=r.get("seconds"),
                        post_commit_error=bool(r.get("post_commit_error")),
                        receipt=r.get("receipt_audit", {}).get("reason"),
                        unread=v.get("unread"),
                        evidence_status=v.get("evidence_status"),
                    )
                )
            if (out / variant / order).is_dir():
                print(variant, order, dict(Counter(x["state"] for x in group)))
                rows.extend(group)
    if rows:
        write_csv(out / "comparison.csv", rows)


def main():
    import fcntl

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run", "report"])
    p.add_argument("--v8", type=Path, default=Path("/mnt/workspace/amb-judge-v8-reviewed"))
    p.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/replay/fixed"),
    )
    p.add_argument(
        "--v7", type=Path, default=Path("/mnt/workspace/amb-judge-pilot-1225c/panel.jsonl")
    )
    p.add_argument("--first", type=Path)
    p.add_argument("--sample", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variants", choices=list(PROTOCOLS), nargs="+", default=["direct"])
    p.add_argument("--orders", choices=["base", "swap", "repeat"], nargs="+", default=["base"])
    p.add_argument("--timeout", type=int, default=1200)
    p.add_argument("--limit", type=int, default=2)
    p.add_argument("--retry-errors", action="store_true")
    args = p.parse_args()
    args.claude = "claude"
    args.effort = "low"
    os.umask(0o077)
    if (
        args.limit < 1
        or args.timeout < 1
        or any(
            args.out.resolve().is_relative_to(x.resolve())
            for x in (args.v8, args.root, args.first)
            if x
        )
    ):
        p.error("Use positive limits and separate output")
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = args.out / "index.json"
    if args.mode == "prepare":
        if not args.first or path.exists():
            p.error("Need --first and a new panel")
        prepare(args)
        return
    index = read(path)
    if args.mode == "report":
        report(args.out, index)
        return
    work = [
        (e, v, o)
        for e in index["items"]
        if not e["review"]
        for v in dict.fromkeys(args.variants)
        for o in dict.fromkeys(args.orders)
    ]
    Random(1226).shuffle(work)
    used = fail = 0
    for e, v, o in work:
        if (args.out / "STOP").exists():
            print("STOP after", used)
            break
        dest = args.out / v / o / (e["id"] + ".json")
        old = read(dest) if dest.exists() else None
        if old and not (args.retry_errors and old.get("error")):
            continue
        data = (args.out / dest.name).read_bytes()
        if sha256(data).hexdigest() != e["digest"]:
            raise ValueError("Item changed")
        item = display(json.loads(data), o == "swap")
        r = run(item, args, judge_cls=PROTOCOLS[v], variant="v10-" + v, receipt_hook=audit)
        r.update(id=e["id"], order=o, digest=e["digest"], split=index["split"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if old:
            save(dest.with_suffix(f".{time_ns()}.retry"), old)
        save(dest, r)
        used += 1
        fail += int("error" in r)
        print("SAVED", e["id"], v, o, r.get("error") or r["verdict"]["label"])
        if used >= args.limit:
            break
    report(args.out, index)
    if fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
