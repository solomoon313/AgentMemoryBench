"""E9: fresh, read-only transfer probes over the Stage 2 snapshot series."""

import argparse
from contextlib import ExitStack, closing
from datetime import timedelta
from pathlib import Path
from time import monotonic
import json
import os
import re

from agentmemorybench.environments import TASKS
from agentmemorybench.environments.locomo import PUBLIC
from agentmemorybench.environments.transfer import Worker
from agentmemorybench.evaluation.efficiency import event_cost
from agentmemorybench.evaluation.locomo import MODEL, online_judge
from agentmemorybench.evaluation.transfer import bind, summarize
from agentmemorybench.memories.base import MemoryUsage
from agentmemorybench.memories.budget import DEFAULT_BUDGET
from agentmemorybench.memories.registry import METHODS, settings_for
from agentmemorybench.memories.runtime import StreamContext
from agentmemorybench.snapshots import Snapshots, digest
from scripts.replay import probe, save


def load_targets(path):
    targets = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        key = row["target_id"]
        if key in targets or not re.fullmatch(r"[a-z]+-[a-zA-Z0-9_-]+", key):
            raise ValueError(f"Duplicate or invalid target ID {key}")
        targets[key] = row
    return targets


def materialize(row, seed):
    variants = row.get("variants", {})
    return {**row, **(variants[str(seed)] if variants else {}), "seed": seed}


def adapter_hashes(data, env):
    return {p.name: digest(p) for p in sorted((data / env).glob("*.py"))}


def plan(args, targets):
    src = args.source.resolve()
    if args.output.resolve().is_relative_to(src) or src.is_relative_to(args.output.resolve()):
        raise ValueError("Keep Transfer output separate from the online suite")
    method = "none" if args.memory == "oracle" else args.memory
    runs = src / "runs"
    if method != "none":
        runs = runs / method
    batch = json.loads((src / "batch.json").read_bytes())
    if batch["settings"]["suite"] != "stage2":
        raise ValueError("Transfer requires Stage 2")
    streams = [f"balanced-5/seed-{s}/locomo-{h}" for s in (1, 2, 3) for h in (2, 6)]
    prefixes = json.loads((args.data / "sources.json").read_bytes())
    contexts = {}
    jobs = []
    manifest = dict(
        method=args.memory,
        model=args.model,
        judge=MODEL,
        data=digest(args.data / "targets.jsonl"),
        sources=digest(args.data / "sources.json"),
        images={env: os.getenv(f"E9_{env.upper()}_IMAGE") for env in TASKS},
        runs={},
        adapters={},
    )
    for slug in streams:
        if slug not in batch["streams"]:
            raise ValueError(f"Missing stream {slug}")
        series = Snapshots(runs / slug)
        spec = series.spec
        if (
            series.memory != method
            or spec["model"] != args.model
            or not spec["judge"]
            or spec["judge_model"] != MODEL
            or slug != f"{spec['task']}/seed-{spec['seed']}/locomo-{spec['history']}"
        ):
            raise ValueError(f"Source model, method, stream or judge mismatch: {slug}")
        if json.loads((series.run / "cost.json").read_bytes())["events"] != series.total or set(
            series.ends
        ) != set(series.data["points"]):
            raise ValueError(f"Missing completed stream or snapshots: {slug}")
        expected = prefixes[slug]
        actual = {
            str(p): e["qa_id"] if e["kind"] == "qa" else f"{e['task']}/{e['index']}"
            for p, e in enumerate(spec["events"])
            if e["kind"] != "session"
        }
        if expected != actual:
            raise ValueError(f"Stage 2 positions differ: {slug}")
        budget = spec.get("retrieval", spec.get(method, {})).get("memory_tokens", DEFAULT_BUDGET)
        if not args.report_only:
            for k, v in settings_for(method, args.tokenizer, budget, "local").items():
                if spec.get(k) != v:
                    raise ValueError(f"Source settings differ: {slug} {k}")
        manifest["runs"][slug] = series.data
        contexts[slug] = StreamContext(series.run, [], None, "local", None, spec, PUBLIC, budget)
        for job in bind(spec, targets.values()):
            jobs.append(dict(stream=slug, **job))
    if {j["target_id"] for j in jobs} != set(targets):
        raise ValueError("One or more targets cannot be bound to any of the six streams")
    for env in {t["environment"] for t in targets.values()} - {"locomo"}:
        manifest["adapters"][env] = adapter_hashes(args.data, env)
    jobs.sort(
        key=lambda j: (
            targets[j["target_id"]]["environment"],
            j["stream"],
            j["mark"],
            j["target_id"],
        )
    )
    return contexts, jobs, manifest


def evaluate(ctx, job, row, out, worker, grade, args):
    tid = row["target_id"]
    qa = row["environment"] == "locomo"
    oracle = None
    if qa:
        target = dict(kind="qa", qa_id=tid, question=row["prompt"])
        if args.memory == "oracle":
            oracle = "\n".join(
                f"{e['date']} {e['speaker']}: {e['text']}" for e in row["reference"]["evidence"]
            )
    else:
        worker.row = row
        target = dict(kind="execution", task=TASKS[row["environment"]], index=tid)
    started = monotonic()
    result = probe(
        ctx,
        job["mark"],
        max(job["sources"]),
        out,
        worker,
        grade,
        args.retries,
        target=target,
        oracle=oracle,
    )
    record = result["record"]
    record.update(elapsed_s=monotonic() - started, update_elapsed_s=0, written=False)
    cost = event_cost(
        record,
        record.get("cli") or json.loads((out / record["trace"]).read_bytes())["cli"],
        MemoryUsage(**result["search"]),
        MemoryUsage(actual_writes=0),
        result["grading"],
        out / record["trace"],
    )
    cost["update_calls"] = 0
    result.update(
        job,
        method=args.memory,
        environment=row["environment"],
        kind=target["kind"],
        seed=ctx.plan["seed"],
        history=ctx.plan["history"],
        source_ids=row["source_ids"],
        reward=record["reward"],
        success=int(record["reward"] == 1),
        cost=cost,
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "output", "data", "tokenizer"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--memory", required=True, choices=[*METHODS, "oracle"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--environment", choices=["locomo", *TASKS])
    ap.add_argument("--verified", type=Path, help="Native checks directory for execution probes")
    ap.add_argument("--limit", type=int)
    calibration = ap.add_mutually_exclusive_group()
    calibration.add_argument("--calibrate-once", action="store_true",
                    help="Development only: one No Memory trial per unique execution target")
    calibration.add_argument("--match-none", type=Path, help="Frozen No Memory calibration plan for development comparisons")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    if args.retries < 0 or (args.limit is not None and args.limit < 1):
        ap.error("invalid limit or retries")
    if args.memory == "oracle":
        if args.environment not in (None, "locomo"):
            ap.error("Oracle applies only to LoCoMo")
        args.environment = "locomo"
    targets = load_targets(args.data / "targets.jsonl")
    accepted = json.loads((args.data / "accepted.json").read_bytes())
    targets = {k: targets[k] for k in accepted}
    if not args.environment:
        ap.error("E9 uses per-environment runs. Supply --environment to avoid duplicate all/ runs.")
    if args.environment:
        targets = {k: v for k, v in targets.items() if v["environment"] == args.environment}
    if not targets:
        ap.error("Empty selection")
    contexts, jobs, manifest = plan(args, targets)
    if args.calibrate_once or args.match_none:
        if args.environment not in TASKS:
            ap.error("Choose one calibration mode and an execution environment")
        if args.calibrate_once != (args.memory == "none"):
            ap.error("Use --calibrate-once for none, --match-none for memory methods")
        # plan() orders by stream. Resolve cross-stream ties without consulting rewards.
        unique = {}
        for job in jobs:
            if job["mark"] == 100:
                unique.setdefault(job["target_id"], job)
        if unique.keys() != targets.keys():
            ap.error("Missing M100 calibration targets")
        jobs = list(unique.values())
        manifest["calibration"] = "unique-target-m100-first-stream"
        if args.match_none:
            reference = json.loads(args.match_none.read_bytes())
            if reference["method"] != "none" or reference["jobs"] != jobs or any(
                reference[k] != manifest[k]
                for k in ("calibration", "model", "judge", "data", "sources", "images", "adapters")
            ):
                ap.error("No Memory plan differs from the current protocol or jobs")
            manifest["baseline_sha256"] = digest(args.match_none)
        args.output = args.output / "calibrate-once"
    out = args.output / args.memory / (args.environment or "all")
    out.mkdir(parents=True, exist_ok=True)
    index = out / "plan.json"
    manifest["jobs"] = jobs
    if index.exists() or args.report_only:
        if json.loads(index.read_bytes()) != manifest:
            ap.error("Changed data or snapshots. Use a separate output directory.")
    else:
        save(index, manifest)
    print(out, len(jobs), "probes", flush=True)
    if args.plan_only:
        return
    fields = (
        "target_id",
        "seed",
        "history",
        "stream",
        "environment",
        "kind",
        "mark",
        "reward",
        "success",
        "cost",
    )
    compact = []
    pending = []
    for j in jobs:
        path = out / j["stream"] / f"{j['mark']:03d}" / (j["target_id"] + ".json")
        if path.exists():
            r = json.loads(path.read_bytes())
            if any(r[k] != v for k, v in j.items()) or r["method"] != args.memory:
                raise ValueError(f"Wrong result at {path}")
            compact.append({k: r[k] for k in fields})
        else:
            pending.append((j, path))
    start = monotonic()
    initial = len(compact)

    def status(state, error=None):
        n = len(compact) - initial
        eta = (monotonic() - start) * (len(jobs) - len(compact)) / n if n else None
        line = f"{state} {len(compact)}/{len(jobs)} ETA {timedelta(seconds=int(eta)) if eta is not None else '-'}"
        print(line, flush=True)
        (out / "status.md").write_text(line + "\n" + (error or ""), encoding="utf8")

    if not args.report_only and pending:
        required = set()
        for job, _ in pending[: args.limit]:
            tid = job["target_id"]
            env = targets[tid]["environment"]
            if env != "locomo":
                seed = contexts[job["stream"]].plan["seed"] if env == "webshop" else 1
                required.add((env, tid, seed))
        if required and not args.verified:
            ap.error("Execution needs --verified DIR from scripts.verify_transfer")
        checked = set()
        for env, tid, seed in sorted(required):
            folder = args.verified / env
            if env not in checked:
                stamp = json.loads((folder / "inputs.json").read_bytes())
                if (
                    stamp["targets"] != manifest["data"]
                    or stamp["adapter"] != manifest["adapters"][env]
                    or stamp["image"] != manifest["images"][env]
                ):
                    ap.error(f"Stale verification for {env}")
                checked.add(env)
            proof = json.loads((folder / f"{tid}-{seed}.json").read_bytes())
            if not proof["passed"] or proof["target_id"] != tid or proof["seed"] != seed:
                ap.error(f"Native validation missing or failed for {tid}, seed {seed}")
        status("RUNNING")
        try:
            if args.memory == "oracle" or METHODS[args.memory].uses_budget:
                from tokenizers import Tokenizer

                encoder = Tokenizer.from_file(str(args.tokenizer))
                encoder.no_padding()
                encoder.no_truncation()
                for ctx in contexts.values():
                    ctx.encoder = encoder
            current = None
            with ExitStack() as stack:
                for j, path in pending[: args.limit]:
                    ctx = contexts[j["stream"]]
                    row = materialize(targets[j["target_id"]], ctx.plan["seed"])
                    env = row["environment"]
                    if current != env:
                        stack.close()
                        current = env
                        grade = worker = None
                        if env == "locomo":
                            questions = out / "questions.jsonl"
                            questions.write_text(
                                "".join(
                                    json.dumps(
                                        dict(
                                            qa_id=t["target_id"],
                                            question=t["prompt"],
                                            answer=[t["reference"]["answer"]],
                                            category=t["category"],
                                        )
                                    )
                                    + "\n"
                                    for t in targets.values()
                                    if t["environment"] == "locomo"
                                ),
                                encoding="utf8",
                            )
                            grade = stack.enter_context(online_judge(questions))
                        else:
                            worker = stack.enter_context(closing(Worker(env, args.data)))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    print("START", j, flush=True)
                    r = evaluate(ctx, j, row, path.parent, worker, grade, args)
                    save(path, r)
                    compact.append({k: r[k] for k in fields})
                    status("RUNNING")
        except (Exception, KeyboardInterrupt) as exc:
            from agentmemorybench.siliconflow import redact

            status("PAUSED", f"{type(exc).__name__}: {redact(str(exc))[:400]}")
            raise
    compact.sort(key=lambda r: (r["stream"], r["mark"], r["target_id"]))
    (out / "cases.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in compact), encoding="utf8"
    )
    done = len(compact) == len(jobs)
    if args.calibrate_once or args.match_none:
        n = len(compact)
        hits = sum(r["reward"] == 1 for r in compact)
        metrics = dict(targets=n, successes=hits, strict_sr=hits / n if n else None)
        print("Calibration strict successes", hits, "/", n, flush=True)
    else:
        metrics = summarize(compact)
    save(out / "summary.json", dict(complete=done, planned=len(jobs), saved=len(compact), metrics=metrics))
    status("COMPLETED" if done else "PARTIAL")


if __name__ == "__main__":
    main()
