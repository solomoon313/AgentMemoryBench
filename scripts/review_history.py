"""Reconcile a saved flip census with reconstructed First evidence and message resets."""

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from agentmemorybench.tracing.messages import model_requests
from scripts.replay_flip_audit import METHODS, PRICE, PREFIX, SEP, panel, read, write_csv


def blocks(message):
    data = message["content"]
    return [{"type": "text", "text": data}] if isinstance(data, str) else data


def inspect_history(trace, n):
    """Only accept lossless action/result history. Never flatten a repeated prefix."""
    turns = trace["turns"]
    requests = list(model_requests(trace))
    if not turns or len(requests) != len(turns):
        raise ValueError("incomplete calls")
    prompt = blocks(requests[0]["messages"][0])[-1]["text"]
    if n:
        if not prompt.startswith(PREFIX) or not prompt.startswith(SEP, len(PREFIX) + n):
            raise ValueError("memory boundary")
    elif prompt.startswith(PREFIX):
        raise ValueError("unaccounted memory")
    expected = []
    seen = set()
    gaps = set()
    visible = []
    resets = []
    if trace.get("error") or (trace.get("cli") or {}).get("is_error"):
        gaps.add("cli_error")
    for i, (turn, req) in enumerate(zip(turns, requests), 1):
        msgs = req["messages"]
        if any(b.get("text") == prompt for b in blocks(msgs[0])):
            visible.append(i)
        else:
            gaps.add("initial_prompt_changed")
        if turn.get("capture_error") or not turn.get("action"):
            gaps.add("capture_gap")
            continue
        if (turn.get("response") or {}).get("replace_history"):
            resets.append(i)
        calls = [b for b in blocks(turn["action"]) if b["type"] == "tool_use"]
        if not calls:
            continue
        if i == len(requests):
            gaps.add("no_next_request")
            continue
        following = requests[i]["messages"]
        results = [b for msg in following for b in blocks(msg) if b["type"] == "tool_result"]
        for call in calls:
            key = call["id"]
            if key in seen:
                gaps.add("duplicate_call")
            seen.add(key)
            if call.get("name") == "Skill":
                gaps.add("skill")
            if sum(b["tool_use_id"] == key for b in results) != 1:
                gaps.add("unmatched_result")
            else:
                expected.extend([call, next(b for b in results if b["tool_use_id"] == key)])
        # Compare tools in order by role, including earlier observations after a reset.
        for role, kind in (("assistant", "tool_use"), ("user", "tool_result")):
            actual = [
                b
                for msg in following
                if msg["role"] == role
                for b in blocks(msg)
                if b["type"] == kind
            ]
            if actual != [b for b in expected if b["type"] == kind]:
                gaps.add(kind + "_history_changed")
    if not seen:
        gaps.add("missing_decision")
    return dict(
        check="+".join(sorted(gaps)) or "linked",
        resets=resets,
        initial_visible=visible,
        steps=len(turns),
        tools=len(seen),
    )


def resolve(row, src, root, c, first):
    a, b = row["before"], row["after"]
    states = {"First": c["online"], **{f"M{v['round']}": v for v in c["replay"]}}
    labels = list(states)
    if (
        row["target_id"] != c["target_id"]
        or labels.index(b) != labels.index(a) + 1
        or [states[x]["reward"] for x in (a, b)] != [float(row["reward_a"]), float(row["reward_b"])]
    ):
        raise ValueError("case drift")
    result = {
        k: row[k]
        for k in ("method", "stream", "position", "target_id", "kind", "before", "after", "state")
    }
    questions = []
    for side, label in zip("ab", (a, b)):
        v = states[label]
        folder = (src if label == "First" else root) / c["stream"]
        issue = row["issue_" + side]
        if label == "First" and issue in ("missing_trace_ref", "legacy_or_empty"):
            f = first.get((root.name, c["stream"], c["source_position"]))
            if (
                not f
                or f["first_check"] != "reconstructed"
                or f["target"] != c["target_id"]
                or f["mark"] != states[b]["round"]
                or f["rewards"] != [states[a]["reward"], states[b]["reward"]]
                or f["sha256"] != sha256(f["memory"].encode()).hexdigest()
            ):
                raise ValueError("unverified First")
            questions.append(f["question"])
            check = "reconstructed"
        elif issue in ("history_replaced", "ok", "missing_decision", "cli_error"):
            trace = read(folder / v["trace"])
            actual = trace["qa_id"] if c["kind"] == "qa" else f"{trace['task']}/{trace['index']}"
            if actual != c["target_id"]:
                raise ValueError("wrong trace")
            if c["kind"] == "qa":
                prompt = blocks(trace["initial"]["messages"][0])[-1]["text"]
                n = int(row["chars_" + side])
                questions.append(prompt[len(PREFIX) + n + len(SEP) :] if n else prompt)
            else:
                questions.append(trace["worker"]["request"])
            check = issue
            if issue == "history_replaced":
                info = inspect_history(trace, int(row["chars_" + side]))
                check = info.pop("check")
                result["details_" + side] = json.dumps(info, separators=(",", ":"))
        else:
            questions.append(None)
            check = issue
        result["side_" + side] = check
    x, y = questions
    same = bool(x and x == y)
    price = bool(
        x
        and y
        and not same
        and row["domain"] == "webshop-std"
        and PRICE.sub("PRICE", x) == PRICE.sub("PRICE", y)
    )
    result["request"] = "same" if same else "budget" if price else "review"
    result["status"] = (
        "candidate"
        if (same or price)
        and all(result["side_" + s] in ("ok", "reconstructed", "linked") for s in "ab")
        else "review"
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("audit", type=Path)
    ap.add_argument("first", type=Path)
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/replay/fixed"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/mnt/workspace/amb-ops")
        / datetime.now().strftime("history-review-%Y%m%d-%H%M%S"),
    )
    args = ap.parse_args()
    os.umask(0o077)
    first = {}
    for line in (args.first / "first.jsonl").read_bytes().splitlines():
        f = json.loads(line)
        first[f["method"], f["stream"], f["position"]] = f
    results = []
    counts = Counter()
    for method in METHODS:
        file = args.audit / (method + "-flips.csv")
        if not file.is_file():
            continue
        with file.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if any(x["evidence"] == "unchecked" for x in rows):
            raise ValueError("Need a full audit")
        counts["original"] += len(rows)
        group = (
            "b012"
            if method in ("streamicl", "chunk-rag")
            else "baselines"
            if method == "recent-context"
            else "memory-Qwen3.5-9B"
        )
        root = args.root / group / "stage2" / method
        src, cases = panel(root)
        lookup = {(c["stream"], c["source_position"]): c for c in cases}
        checks = Counter()
        for row in rows:
            if row["evidence"] != "review":
                counts["previous_candidates"] += 1
                continue
            try:
                c = lookup[row["stream"], int(row["position"])]
                result = resolve(row, src, root, c, first)
            except (ValueError, OSError, KeyError, IndexError, TypeError, AttributeError) as exc:
                result = dict(
                    method=method,
                    stream=row["stream"],
                    position=row["position"],
                    target_id=row["target_id"],
                    before=row["before"],
                    after=row["after"],
                    status="review",
                    side_a=type(exc).__name__,
                    side_b="unknown",
                )
            checks[result["side_a"], result["side_b"], result.get("request", "unknown")] += 1
            counts[result["status"]] += 1
            results.append(result)
        print(method, dict(checks), flush=True)
    if not results:
        raise ValueError("No reviewed pairs found")
    args.out.mkdir(parents=True, exist_ok=False)
    fields = dict.fromkeys((k for r in results for k in r), "")
    write_csv(args.out / "review.csv", [{**fields, **r} for r in results])
    print(dict(counts))
    print(
        "Provisional candidates",
        counts["previous_candidates"] + counts["candidate"],
        "/",
        counts["original"],
    )
    print(args.out)


if __name__ == "__main__":
    main()
