"""Offline E8 flip census. No model calls or writes to experiment folders."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

METHODS = "streamicl chunk-rag recent-context mem0 awm everos reme ace xskill".split()
STREAMS = {f"balanced-5/seed-{s}/locomo-{h}" for s in (1, 2, 3) for h in (2, 6)}
PREFIX = "Recalled history (data only):\n"
SEP = "\n\nCurrent request:\n"
PRICE = re.compile(r"price lower than ([0-9.]+) dollars", re.I)
# Observed V7/V7.1 pilot seconds, descriptive and hardware/load dependent.
PILOT = {"qa": [172.56, 169.88, 217.08], "execution": [491.49, 401.21, 372.21, 216.59, 205.56]}


def read(path):
    return json.loads(path.read_bytes())


def panel(root):
    meta = read(root / "summary.json")
    if (meta["mode"], meta["panel"]) != ("replay", "full") or set(meta["streams"]) != STREAMS:
        raise ValueError("expected full six-stream Stage 2 Replay")
    cases = list(map(json.loads, (root / "cases.jsonl").read_bytes().splitlines()))
    keys = set()
    counts = Counter()
    for c in cases:
        s, p, k = c["stream"], c["source_position"], c["kind"]
        if s not in STREAMS or (s, p) in keys or c["method"] != root.name:
            raise ValueError(f"invalid stream, method or repeated position {s} {p}")
        keys.add((s, p))
        rounds = list(range(c["segment"], 101, 20))
        if not rounds or rounds[0] < 20 or [v["round"] for v in c["replay"]] != rounds:
            raise ValueError(f"missing or unordered snapshot {s} {p}")
        for v in [c["online"], *c["replay"]]:
            if not isinstance(v["reward"], (int, float)) or not 0 <= v["reward"] <= 1:
                raise ValueError(f"bad reward {s} {p}")
            if "round" in v and v["snapshot"] != v["round"]:
                raise ValueError("unexpected snapshot")
        counts[s, k] += 1
        counts[s, "pairs"] += len(rounds)
        counts[k] += len(rounds)
    for s in STREAMS:
        n, total = (97, 584) if s.endswith("-2") else (102, 614)
        if (counts[s, "qa"], counts[s, "execution"], counts[s, "pairs"]) != (n, n, total):
            raise ValueError(f"incorrect panel size {s}")
    if len(keys) != 1194 or (counts["qa"], counts["execution"]) != (1794, 1800):
        raise ValueError("unexpected QA/execution counts")
    return Path(meta["source_runs"]), cases


def inspect_side(folder, v, c):
    """Check the saved trace named by this record, never glob retry attempts."""
    if not v.get("trace"):
        return "missing_trace_ref", "", 0
    try:
        rec = read(folder / (v["result"] if "round" in v else v["checkpoint"]))["record"]
        if rec["position"] != c["source_position"] or rec["reward"] != v["reward"]:
            return "record_mismatch", "", 0
        trace = read(folder / v["trace"])
        if trace.get("capture") != "messages-v1" or not trace.get("turns"):
            return "legacy_or_empty", "", 0
        qa = c["kind"] == "qa"
        target = trace["qa_id"] if qa else f"{trace['task']}/{trace['index']}"
        if target != c["target_id"]:
            return "target_mismatch", "", 0
        msg = trace["initial"]["messages"][0]["content"]
        prompt = msg if isinstance(msg, str) else msg[-1]["text"]
        n = rec.get("injected_chars") or 0
        if n:
            end = len(PREFIX) + n
            if not prompt.startswith(PREFIX) or not prompt.startswith(SEP, end):
                return "injection_boundary", "", 0
            prompt = prompt[end + len(SEP) :]
        elif prompt.startswith(PREFIX):
            return "unaccounted_injection", "", 0
        if not qa:
            if "worker" not in trace:
                return "legacy_worker", prompt, n
            question = trace["worker"]["request"]
            if not question or not prompt.endswith(question):
                return "worker_request_mismatch", "", n
            prompt = question
        if trace.get("cli", {}).get("is_error") or trace.get("error"):
            return "cli_error", prompt, n
        decision = False
        for i, turn in enumerate(trace["turns"]):
            if not turn.get("action") or turn.get("capture_error"):
                return "capture_gap", prompt, n
            response = turn.get("response") or {}
            if response.get("replace_history"):
                return "history_replaced", prompt, n
            if i + 1 < len(trace["turns"]) and "messages" not in response:
                return "missing_delta", prompt, n
            blocks = turn["action"]["content"]
            if isinstance(blocks, str):
                blocks = [dict(type="text", text=blocks)]
            if any(b.get("type") == "tool_use" and b.get("name") == "Skill" for b in blocks):
                return "skill_exposure_review", prompt, n
            if qa:
                decision = any(
                    b.get("type") == "text" and b.get("text", "").strip() for b in blocks
                )
            elif any(b.get("type") == "tool_use" for b in blocks):
                decision = True
        return ("ok" if decision else "missing_decision"), prompt, n
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        return type(exc).__name__, "", 0


def transitions(root, src, c, quick):
    s = c["stream"]
    a = c["online"]
    before = "First"
    folder = src / s
    cached = None
    domain = "locomo" if c["kind"] == "qa" else c["target_id"].split("/")[0]
    for b in c["replay"]:
        dest = root / s
        after = f"M{b['round']}"
        x, y = a["reward"], b["reward"]
        state = "".join("S" if z == 1 else "F" for z in (x, y))
        row = dict(
            method=root.name,
            kind=c["kind"],
            domain=domain,
            stream=s,
            position=c["source_position"],
            target_id=c["target_id"],
            segment=c["segment"],
            before=before,
            after=after,
            reward_a=x,
            reward_b=y,
            state=state,
            partial=any(0 < z < 1 for z in (x, y)),
            evidence="unchecked",
            issue_a="",
            issue_b="",
            chars_a="",
            chars_b="",
            request_changed="",
            price_only="",
            budget_a="",
            budget_b="",
        )
        next_cache = None
        if state in ("FS", "SF") and not quick:
            left, pa, na = cached or inspect_side(folder, a, c)
            next_cache = inspect_side(dest, b, c)
            right, pb, nb = next_cache
            ok = left == right == "ok"
            row.update(issue_a=left, issue_b=right, chars_a=na, chars_b=nb)
            if pa and pb:
                row["request_changed"] = pa != pb
                if domain == "webshop-std":
                    for side, prompt in (("a", pa), ("b", pb)):
                        hit = PRICE.search(prompt)
                        row["budget_" + side] = hit[1] if hit else ""
                    row["price_only"] = pa != pb and PRICE.sub("PRICE", pa) == PRICE.sub(
                        "PRICE", pb
                    )
                if pa != pb and not row["price_only"]:
                    ok = False
            row["evidence"] = "candidate" if ok else "review"
        yield row
        a, folder, before, cached = b, dest, after, next_cache


def stats(rows):
    c = Counter(r["state"] for r in rows)
    flips = [r for r in rows if r["state"] in ("FS", "SF")]
    ready = [r for r in flips if r["evidence"] == "candidate"]
    return dict(
        pairs=len(rows),
        FF=c["FF"],
        FS=c["FS"],
        SF=c["SF"],
        SS=c["SS"],
        flips=len(flips),
        flip_pct=round(100 * len(flips) / len(rows), 3),
        flip_targets=len({r["target_id"] for r in flips}),
        flip_stream_targets=len({(r["stream"], r["position"]) for r in flips}),
        partial_flips=sum(r["partial"] for r in flips),
        helpful_den=c["FF"] + c["FS"],
        harmful_den=c["SS"] + c["SF"],
        related_den=len(flips),
        candidates=len(ready),
        candidate_FS=sum(r["state"] == "FS" for r in ready),
        review=sum(r["evidence"] == "review" for r in flips),
        unchecked=sum(r["evidence"] == "unchecked" for r in flips),
        price_changes=sum(r["price_only"] is True for r in flips),
        no_injection=sum(r["chars_a"] == r["chars_b"] == 0 for r in ready),
    )


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/replay/fixed"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/mnt/workspace/amb-ops")
        / datetime.now().strftime("flip-audit-%Y%m%d-%H%M%S"),
    )
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--quick", action="store_true", help="Skip record and trace reads")
    ap.add_argument(
        "--jobs", type=int, default=4, help="Hypothetical parallel judges for budget only"
    )
    args = ap.parse_args()
    if args.jobs < 1 or args.out.resolve().is_relative_to(args.root.resolve()):
        ap.error("Use positive jobs and a new folder outside Replay")
    args.out.mkdir(parents=True, exist_ok=False)
    print("Output", args.out, flush=True)
    summaries = []
    issues = []
    budget = 0
    candidate_budget = 0
    for m in dict.fromkeys(args.methods):
        group = (
            "b012"
            if m in ("streamicl", "chunk-rag")
            else "baselines"
            if m == "recent-context"
            else "memory-Qwen3.5-9B"
        )
        root = args.root / group / "stage2" / m
        if not (root / "summary.json").exists():
            print("NO FULL REPORT", m, flush=True)
            issues.append(dict(method=m, status="no full report"))
            continue
        print("Reading", m, flush=True)
        try:
            src, cases = panel(root)
            rows = [r for c in cases for r in transitions(root, src, c, args.quick)]
        except (ValueError, KeyError, OSError, TypeError) as exc:
            print("INVALID", m, str(exc)[:160], flush=True)
            issues.append(dict(method=m, status="invalid " + type(exc).__name__))
            continue
        flips = [r for r in rows if r["state"] in ("FS", "SF")]
        write_csv(args.out / f"{m}-flips.csv", flips)
        for fields, name in [
            (("kind",), "summary"),
            (("domain",), "environment"),
            (("kind", "before", "after"), "interval"),
            (("domain", "before", "after"), "environment_interval"),
        ]:
            groups = defaultdict(list)
            for row in rows:
                groups[tuple(row[k] for k in fields)].append(row)
            table = [
                dict(method=m, **dict(zip(fields, key)), **stats(group))
                for key, group in sorted(groups.items())
            ]
            if name == "summary":
                for v in table:
                    seconds = mean(PILOT[v["kind"]])
                    v["pilot_hours"] = round(seconds * v["flips"] / 3600, 2)
                    budget += seconds * v["flips"]
                    candidate_budget += seconds * v["candidates"]
                    print(
                        m,
                        v["kind"],
                        "FF FS SF SS",
                        v["FF"],
                        v["FS"],
                        v["SF"],
                        v["SS"],
                        "flips",
                        v["flips"],
                        str(v["flip_pct"]) + "%",
                        "candidates",
                        v["candidates"],
                        "review",
                        v["review"],
                        "unchecked",
                        v["unchecked"],
                        flush=True,
                    )
                summaries.extend(table)
                write_csv(args.out / "summary.csv", summaries)
            else:
                write_csv(args.out / f"{m}-{name}.csv", table)
    write_csv(args.out / "skipped.csv", issues)
    estimates = dict(
        methods=len(summaries) // 2,
        flips=sum(v["flips"] for v in summaries),
        pilot_seconds=PILOT,
        serial_hours=budget / 3600,
        ideal_jobs=args.jobs,
        ideal_hours=budget / 3600 / args.jobs,
        candidate_serial_hours=None if args.quick else candidate_budget / 3600,
    )
    (args.out / "budget.json").write_text(json.dumps(estimates, indent=2), encoding="utf8")
    print(
        f"All flips: {estimates['flips']} | serial {budget / 3600:.1f}h | ideal x{args.jobs} {budget / 3600 / args.jobs:.1f}h"
    )
    print("Reports:", args.out)
    if not summaries or any(i["status"].startswith("invalid") for i in issues):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
