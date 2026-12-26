"""Frozen E8 flip attribution via Claude Code and four local MCP tools."""

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from time import time_ns
from scripts.replay_flip_audit import METHODS, panel, read, write_csv
from .evidence import pair
from .judge import Judge
from .runner import run


def save(path, item):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(item, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def prepare(args):
    first = {}
    if args.first:
        for line in (args.first / "first.jsonl").read_bytes().splitlines():
            r = json.loads(line)
            first[r["method"], r["stream"], r["position"]] = r
    for m in args.methods:
        group = (
            "b012"
            if m in ("streamicl", "chunk-rag")
            else "baselines"
            if m == "recent-context"
            else "memory-Qwen3.5-9B"
        )
        root = args.root / group / "stage2" / m
        if not (root / "summary.json").is_file():
            print("PENDING", m)
            continue
        dest = args.out / m
        if (dest / "panel.json").exists():
            print("FROZEN", m)
            continue
        if m in ("streamicl", "chunk-rag") and not any(k[0] == m for k in first):
            raise ValueError(f"Pass --first with reconstructed {m} evidence before freezing")
        src, rows = panel(root)
        dest.mkdir(exist_ok=True)
        counts = defaultdict(Counter)
        ids = []
        reasons = Counter()
        for c in rows:
            a = c["online"]
            for b in c["replay"]:
                state = "".join("S" if v["reward"] == 1 else "F" for v in (a, b))
                counts[c["kind"]][state] += 1
                if state in ("FS", "SF"):
                    item = pair(c, a, b, src, root, first)
                    if "case" in item:
                        Judge(item)
                    else:
                        reasons[item["review"]] += 1
                    file = dest / (item["id"] + ".json")
                    save(file, item)
                    ids.append(
                        dict(
                            id=item["id"],
                            digest=sha256(file.read_bytes()).hexdigest(),
                            kind=c["kind"],
                            direction=item["meta"]["direction"],
                            flags=item["meta"]["flags"],
                            review=item.get("review"),
                        )
                    )
                a = b
        flags = Counter(
            flag for e in ids if not e["review"] for flag in set(sum(e["flags"].values(), []))
        )
        print(
            "PREPARED",
            m,
            len(ids),
            "eligible",
            len(ids) - sum(reasons.values()),
            "flags",
            dict(flags),
            "review",
            dict(reasons),
        )
        save(dest / "panel.json", dict(counts=counts, items=ids))


def report(out, methods):
    table = []
    details = []
    for m in methods:
        dest = out / m
        if not (dest / "panel.json").exists():
            continue
        p = read(dest / "panel.json")
        for kind, c in p["counts"].items():
            counts = Counter()
            for entry in p["items"]:
                if entry["kind"] != kind:
                    continue
                path = dest / "results" / (entry["id"] + ".json")
                state = "review" if entry["review"] else "pending"
                if path.exists():
                    r = read(path)
                    if r["digest"] != entry["digest"]:
                        raise ValueError("Panel changed")
                    v = r.get("verdict", {})
                    state = v.get("label", "error")
                    if state == "related":
                        counts[entry["direction"]] += 1
                    counts["scoring_review"] += int(v.get("scoring_review", False))
                    details.append(
                        dict(
                            method=m,
                            kind=kind,
                            id=entry["id"],
                            direction=entry["direction"],
                            label=state,
                            side_effect=v.get("effect"),
                            side=v.get("side"),
                            memory_id=v.get("memory_id"),
                            price=v.get("price_check"),
                            seconds=r["seconds"],
                            scoring_review=v.get("scoring_review"),
                        )
                    )
                counts[state] += 1
            den = [
                c.get("FF", 0) + c.get("FS", 0),
                c.get("SS", 0) + c.get("SF", 0),
                c.get("FS", 0) + c.get("SF", 0),
            ]
            stats = dict(
                method=m,
                kind=kind,
                flips=den[2],
                **{
                    k: counts[k]
                    for k in (
                        "pending",
                        "error",
                        "review",
                        "insufficient",
                        "unrelated",
                        "related",
                        "scoring_review",
                    )
                },
            )
            for name, key, n in zip(
                ("helpful", "harmful", "related"), ("gain", "loss", "related"), den
            ):
                stats[name + "_n"] = n
                stats[name + "_count"] = counts[key]
                stats[name + "_pct"] = (
                    round(100 * counts[key] / n, 3)
                    if n >= 30 and not counts["pending"] and not counts["error"]
                    else None
                )
            print(
                m,
                kind,
                "flips",
                den[2],
                "valid",
                sum(counts[k] for k in ("related", "unrelated", "insufficient")),
                "pending",
                counts["pending"],
                "errors",
                counts["error"],
                "review",
                counts["review"],
            )
            stats["coverage_pct"] = (
                round(
                    100
                    * (den[2] - counts["pending"] - counts["error"] - counts["review"])
                    / den[2],
                    3,
                )
                if den[2]
                else None
            )
            table.append(stats)
    return table, details


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["prepare", "smoke", "run", "status", "report"])
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/replay/fixed"),
    )
    ap.add_argument("--out", type=Path, default=Path("/mnt/workspace/amb-judge-v8"))
    ap.add_argument("--first", type=Path)
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--timeout", type=int, default=600)
    retries = ap.add_mutually_exclusive_group()
    retries.add_argument("--retry-errors", action="store_true")
    retries.add_argument(
        "--retry-only", action="store_true", help="Only saved failures, no new cases"
    )
    args = ap.parse_args()
    args.claude = "claude"
    args.effort = "low"
    args.methods = list(dict.fromkeys(args.methods))
    if args.jobs < 1 or args.timeout < 1 or (args.limit is not None and args.limit < 1):
        ap.error("positive limits required")
    os.umask(0o077)
    if args.out.resolve().is_relative_to(args.root.resolve()):
        ap.error("Separate output required")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "status":
        report(args.out, args.methods)
        return
    import fcntl

    lock = (args.out / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.mode == "prepare":
        prepare(args)
    failed = 0
    if args.mode in ("smoke", "run"):
        work = []
        for m in args.methods:
            dest = args.out / m
            if not (dest / "panel.json").exists():
                continue
            (dest / "results").mkdir(exist_ok=True)
            for entry in read(dest / "panel.json")["items"]:
                if entry["review"]:
                    continue
                path = dest / "results" / (entry["id"] + ".json")
                if path.exists():
                    if not (args.retry_errors or args.retry_only):
                        continue
                    prior = read(path)
                    if "error" not in prior or "verdict" in prior:
                        continue
                    if prior["digest"] != entry["digest"]:
                        raise ValueError("Failed result belongs to a different case")
                elif args.retry_only:
                    continue
                work.append((path, entry))
        if args.mode == "smoke":
            picks = {}
            for job in work:
                entry = job[1]
                flags = sum(entry["flags"].values(), [])
                for name in (
                    "text_exit",
                    "post_terminal_error",
                    "reconstructed",
                    "history_replaced",
                ):
                    if name in flags:
                        picks.setdefault(name, job)
            work = list({x[0]: x for x in picks.values()}.values()) or work[:1]
        work = work[: args.limit]

        def execute(job):
            path, entry = job
            data = (path.parent.parent / path.name).read_bytes()
            if sha256(data).hexdigest() != entry["digest"]:
                raise ValueError("Frozen case changed")
            row = run(json.loads(data), args)
            row["digest"] = entry["digest"]
            if path.exists():
                save(path.with_suffix(f".{time_ns()}.retry"), read(path))
            save(path, row)
            return row.get("verdict", {}).get("label", "error")

        if not any((args.out / m / "panel.json").exists() for m in args.methods):
            ap.error("No prepared panels. Run prepare first.")
        print("Scheduled", len(work))
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(execute, job): job[0] for job in work}
            for i, f in enumerate(as_completed(futures), 1):
                try:
                    label = f.result()
                except Exception as exc:
                    label = "error"
                    print("FAILED", futures[f].stem, type(exc).__name__)
                    failed += 1
                    continue
                failed += label == "error"
                print("SAVED", i, len(work), futures[f].stem, label)
    table, details = report(args.out, METHODS)
    if table:
        write_csv(args.out / "summary.csv", table)
        write_csv(args.out / "cases.csv", details)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
