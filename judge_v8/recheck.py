"""Offline recheck of frozen V8 review pairs. Never modify production cases or verdicts."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path

from judge_v8.evidence import pair
from judge_v8.judge import Judge
from scripts.replay_flip_audit import METHODS, panel, read, write_csv


def missing_steps(trace):
    worker = trace.get("worker", trace)["turns"]
    missing = [j for j, w in enumerate(worker, 1) if "response" not in w]
    if not missing:
        return []
    calls = []
    errors = set()
    for turn in trace["turns"]:
        content = (turn.get("action") or {}).get("content")
        if isinstance(content, list):
            calls.extend(b for b in content if b["type"] == "tool_use")
        for msg in (turn.get("response") or {}).get("messages", []):
            if isinstance(msg["content"], list):
                errors.update(
                    b.get("tool_use_id")
                    for b in msg["content"]
                    if b["type"] == "tool_result" and b.get("is_error") is True
                )
    aligned = len(calls) == len(worker)
    if aligned:
        for b, w in zip(calls, worker):
            tools = w["action"].get("tool_calls", [])
            if len(tools) != 1:
                aligned = False
                break
            fn = tools[0]["function"]
            if (b["name"].removeprefix("mcp__amb__"), b["input"]) != (
                fn["name"],
                json.loads(fn["arguments"]),
            ):
                aligned = False
                break
    return [
        dict(
            step=j,
            total=len(worker),
            ordered_match=aligned,
            error_receipt=calls[j - 1]["id"] in errors if aligned else None,
            later_finish=any((w.get("response") or {}).get("finish") for w in worker[j:]),
        )
        for j in missing
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--first", type=Path, required=True)
    ap.add_argument("--panel", type=Path, default=Path("/mnt/workspace/amb-judge-v8"))
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/replay/fixed"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/mnt/workspace/amb-ops")
        / datetime.now().strftime("v8-recheck-%Y%m%d-%H%M%S"),
    )
    args = ap.parse_args()
    os.umask(0o077)
    if any(
        args.out.resolve().is_relative_to(p.resolve()) for p in (args.root, args.first, args.panel)
    ):
        ap.error("Choose a separate output folder")
    first = {}
    for line in (args.first / "first.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        first[row["method"], row["stream"], row["position"]] = row
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for m in METHODS:
        dest = args.panel / m
        if not (dest / "panel.json").is_file():
            continue
        held = [x for x in read(dest / "panel.json")["items"] if x["review"]]
        if not held:
            continue
        group = (
            "b012"
            if m in ("streamicl", "chunk-rag")
            else "baselines"
            if m == "recent-context"
            else "memory-Qwen3.5-9B"
        )
        root = args.root / group / "stage2" / m
        src, cases = panel(root)
        lookup = {(c["stream"], c["source_position"]): c for c in cases}
        for entry in held:
            cid = entry["id"]
            data = (dest / (cid + ".json")).read_bytes()
            if sha256(data).hexdigest() != entry["digest"]:
                raise ValueError("Frozen item changed")
            meta = json.loads(data)["meta"]
            slug = meta["stream"]
            c = lookup[slug, meta["position"]]
            states = {"First": c["online"], **{f"M{v['round']}": v for v in c["replay"]}}
            a, b = states[meta["before"]], states[meta["after"]]
            item = pair(c, a, b, src, root, first, recheck=True)
            if item["id"] != cid or item["meta"]["rewards"] != meta["rewards"]:
                raise ValueError("Pair or scores changed")
            if "case" in item:
                Judge(item)
            missing = {}
            if entry["review"] == "KeyError":
                for s, v in zip("AB", (a, b)):
                    trace = read((root if "round" in v else src) / slug / v["trace"])
                    missing[s] = missing_steps(trace)
            result = item.get("review", "candidate")
            flags = item["meta"]["flags"]
            if "case" in item and any("worker_response_gap" in f for f in flags.values()):
                result = "gap_review"
                item["review"] = result
            print(
                m, c["target_id"], meta["before"], meta["after"], result, flags, missing, flush=True
            )
            rows.append(
                dict(
                    id=cid,
                    method=m,
                    target=c["target_id"],
                    original=entry["review"],
                    result=result,
                    flags=json.dumps(flags),
                    missing=json.dumps(missing),
                )
            )
            (args.out / (cid + ".json")).write_text(
                json.dumps(item, ensure_ascii=False), encoding="utf8"
            )
    if not rows:
        raise SystemExit("No review cases found")
    write_csv(args.out / "audit.csv", rows)
    print("Pairs", len(rows), dict(Counter(x["result"] for x in rows)))
    print("Private output", args.out)


if __name__ == "__main__":
    main()
