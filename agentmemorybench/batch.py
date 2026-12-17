"""Run matched online streams, in order within each stream."""

import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import Counter
from queue import Empty
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from . import siliconflow
from .environments import TASKS, Controller
from .environments.controller import DEFAULT_URL
from .environments.locomo import PUBLIC, load_histories
from .evaluation.efficiency import memory_metrics
from .evaluation.locomo import MODEL, judge_api_key
from .memories.mem0.memory import SESSION_FORMAT
from .memories.reme import memory as reme
from .memories.awm import memory as awm
from .memories.everos.memory import PROTOCOL
from .memories.retrieval import ENDPOINTS
from .runner import DEFAULT_BUDGET, MEMORIES, StreamPaused, run_stream
from .scenarios.mixed_stream import DOMAINS, assignments, write_plan
from .status import Monitor, count_event


def freeze(root: Path, suite: str, seeds: list[int], controller: Controller, data: Path):
    histories = load_histories(data)
    if suite == "smoke":
        tasks, users = ("db", "os"), (6,)
    elif suite == "stage1":
        tasks, users = DOMAINS, (6, 2)
    elif suite == "stage2":
        tasks, users = ("balanced-5",), sorted(histories)
    elif suite == "controlled":
        tasks, users = (*DOMAINS, "balanced-5"), (6, 2)
    else:
        tasks, users = ("ms-all",), sorted(histories)
    domains = tasks if suite == "smoke" else DOMAINS
    pools = {d: controller.get_indices(TASKS[d]) for d in domains}
    streams = []
    for seed in seeds:
        draws = {
            task: assignments(
                histories, {task: pools[task]} if task in pools else pools, task, seed
            )
            for task in tasks
        }
        for user in users:
            for task in tasks:
                slug = f"{task}/seed-{seed}/locomo-{user}"
                write_plan(
                    root / "plans" / slug,
                    task,
                    seed,
                    user,
                    histories[user],
                    draws[task][user],
                    2 if suite == "smoke" else None,
                )
                streams.append(slug)
    return streams


def run_one(
    slug: str,
    memory: str = "none",
    *,
    root: Path,
    url: str,
    model: str,
    retries: int,
    tokenizer: Path | None = None,
    memory_tokens: int = DEFAULT_BUDGET,
    embedding_backend: str = "local",
    updates=None,
    global_pause=None,
    judge_slots=None,
    memory_slots=None,
    data: Path = PUBLIC,
) -> tuple[str, bool]:
    name = slug if memory == "none" else f"{memory}/{slug}"
    run = root / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    log_path = run / f"run-{time.time_ns()}.log"
    current = (0, 0, "Loading")

    counts = Counter()

    def progress(done, total, phase, records=None):
        nonlocal current
        current = (done, total, phase)
        if updates is not None:
            version = None
            if records is not None:
                for record in records:
                    count_event(counts, record)
                    version = (record.get("cli") or {}).get("claude_code_version") or version
            updates.put(
                (name, *current, "running", None, counts if records is not None else None, version)
            )

    progress(*current)
    failure = None
    with log_path.open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            run_stream(
                root / "plans" / slug / "manifest.json",
                root / "runs",
                Controller(url),
                model=model,
                memory=memory,
                tokenizer=tokenizer if memory != "none" else None,
                memory_tokens=memory_tokens,
                embedding_backend=embedding_backend,
                judge=True,
                resume_dir=run,
                retries=retries,
                progress=progress,
                global_pause=global_pause,
                judge_slots=judge_slots,
                memory_slots=memory_slots,
                data=data,
            )
            status = "complete"
        except StreamPaused:
            status = "paused"
            print(f"{current}: stopped at batch pause", flush=True)
        except Exception as exc:
            if global_pause is not None:
                global_pause.set()
            status = "paused"
            detail = siliconflow.redact(str(exc))
            print(f"{current}: {type(exc).__name__}: {detail}", flush=True)
            failure = f"{type(exc).__name__}: {detail[:350]}"
    if updates is not None:
        updates.put((name, *current, status, failure, None, None))
    return name, status == "complete"


def run_parallel(
    worker, pending, jobs, plain, completed=0, judge_jobs=2, memory_jobs=2, monitor=None
):
    """Only the parent writes to the terminal. Reuse a row when a slot opens."""
    from rich.progress import BarColumn, Progress, TextColumn, TimeElapsedColumn
    from rich.table import Column

    count = min(jobs, len(pending))
    ctx = get_context("spawn")
    with ctx.Manager() as manager, ctx.Pool(count) as pool:
        updates = manager.Queue()

        global_pause = manager.Event()
        worker = partial(
            worker,
            updates=updates,
            global_pause=global_pause,
            judge_slots=manager.BoundedSemaphore(judge_jobs),
            memory_slots=manager.BoundedSemaphore(memory_jobs),
        )
        # Submit only occupied slots so a global pause leaves queued streams untouched.
        results = [
            pool.apply_async(worker, job, error_callback=updates.put) for job in pending[:count]
        ]
        display = Progress(
            TextColumn("{task.description}", style="bold cyan", table_column=Column(no_wrap=True)),
            BarColumn(bar_width=None, table_column=Column(ratio=1, min_width=6)),
            TextColumn("{task.completed:.0f}/{task.total:.0f}"),
            TextColumn("{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            TextColumn("{task.fields[phase]}", markup=False, table_column=Column(no_wrap=True)),
            disable=plain,
            expand=True,
            redirect_stdout=False,
            redirect_stderr=False,
        )
        with display:
            total_runs = completed + len(pending)
            overall = display.add_task(
                "AgentMemoryBench", total=total_runs, completed=completed, phase="streams"
            )
            free = [display.add_task("Idle", total=1, phase="", start=False) for _ in range(count)]
            active = {}
            paused = 0
            finished = 0
            reason = None
            pausing = False
            if monitor:
                monitor.write("RUNNING")
            while finished < len(results):
                if monitor and time.monotonic() >= monitor.next_refresh:
                    monitor.write("PAUSING" if pausing else "RUNNING")
                try:
                    update = updates.get(
                        timeout=max(0, monitor.next_refresh - time.monotonic()) if monitor else None
                    )
                except Empty:
                    continue
                if isinstance(update, BaseException):
                    raise update
                name, done, total, phase, status, failure, counts, version = update
                if monitor:
                    monitor.update(*update)
                    if (failure and not reason) or (not pausing and status == "paused"):
                        pausing = True
                        monitor.write("PAUSING")
                if failure and reason is None:
                    reason = f"{name} | {phase} | saved {done}/{total} | {failure}"
                    display.console.print(
                        f"GLOBAL PAUSE | {reason}", style="bold red", markup=False
                    )
                if name not in active:
                    active[name] = free.pop(0)
                    display.reset(active[name], description=name, total=max(1, total), phase=phase)
                slot = active[name]
                display.update(slot, completed=done, total=max(1, total), phase=phase)
                if status != "running":
                    finished += 1
                    free.append(active.pop(name))
                    paused += status == "paused"
                    completed += status == "complete"
                    display.update(overall, completed=completed, phase=f"{paused} paused")
                    display.update(slot, phase=status, visible=status == "complete")
                    if len(results) < len(pending) and not global_pause.is_set():
                        results.append(
                            pool.apply_async(
                                worker, pending[len(results)], error_callback=updates.put
                            )
                        )
                if status == "paused":
                    message = f"PAUSED  {name}  {done}/{total}  {phase}  |  --resume {name}"
                    display.console.print(message, style="bold yellow", markup=False)
                elif plain and (
                    phase in {"Ready", "Saved"} or "retry" in phase or status == "complete"
                ):
                    print(
                        f"{name}  {done}/{total}  {phase if status == 'running' else status}",
                        flush=True,
                    )
        if global_pause.is_set():
            print(
                f"Batch stopped | {completed}/{total_runs} complete, {paused} paused, {len(pending) - len(results)} not started"
            )
        return [result.get() for result in results]


def report(root: Path, streams: list[str]):
    metrics = (
        "agent_tokens memory_llm_tokens embedding_tokens rerank_tokens "
        "retrieved_items retrieved_tokens injected_items injected_tokens truncated_tokens "
        "search_calls update_calls search_elapsed_s update_elapsed_s snapshot_elapsed_s "
        "update_excl_snapshot_s memory_llm_calls embedding_calls rerank_calls judge_calls"
    ).split()
    fields = [
        "stream",
        "status",
        "qa",
        "qa_correct",
        "qa_accuracy",
        "execution",
        "successes",
        "success_rate",
        *metrics,
        "truncation_rate",
        "writes",
        "actions",
        "wall_elapsed_s",
    ]
    rows = []
    for slug in streams:
        path = root / "runs" / slug / "cost.json"
        if not path.exists():
            rows.append(dict(stream=slug, status="incomplete"))
            continue
        cost = json.loads(path.read_text(encoding="utf-8"))
        qa = cost["by_kind"]["qa"]["count"]
        execution = cost["by_kind"]["execution"]["count"]
        total = memory_metrics(cost["total"])
        rows.append(
            dict(
                stream=slug,
                status="complete",
                qa=qa,
                qa_correct=cost["qa_correct"],
                qa_accuracy=cost["qa_correct"] / qa,
                execution=execution,
                successes=cost["execution_successes"],
                success_rate=cost["execution_successes"] / execution,
                **{k: total.get(k) for k in metrics},
                truncation_rate=cost.get("truncation_rate", 0),
                writes=total["actual_writes"],
                actions=total["action_count"],
                wall_elapsed_s=cost["wall_elapsed_s"],
            )
        )
    path = root / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{sum(r['status'] == 'complete' for r in rows)}/{len(rows)} complete | {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["smoke", "stage1", "stage2", "controlled", "ms-all"])
    parser.add_argument("--output", type=Path, default=Path("outputs/b0"))
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--data", type=Path, default=PUBLIC)
    parser.add_argument("--memory", choices=MEMORIES, nargs="+", default=["none"])
    parser.add_argument("--memory-tokens", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--embedding-backend", choices=ENDPOINTS, default="local")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--plans-from", type=Path, help="Existing suite directory with batch.json")
    parser.add_argument("--jobs", type=int, default=2, help="Maximum simultaneous streams")
    parser.add_argument(
        "--judge-jobs",
        type=int,
        default=2,
        help="Maximum concurrent LoCoMo judge requests in this batch",
    )
    parser.add_argument(
        "--memory-jobs",
        type=int,
        default=2,
        help="Maximum concurrent memory LLM requests in this batch",
    )
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--retries", type=int, default=5, help="Extra attempts per failed stage")
    parser.add_argument(
        "--resume", metavar="STREAM", help="Continue just this stream from batch.json"
    )
    parser.add_argument("--plain", action="store_true", help="Line-based progress for log files")
    parser.add_argument("--plan-only", action="store_true", help="Freeze plans without model calls")
    args = parser.parse_args()
    seeds = args.seeds or ([1] if args.suite == "smoke" else [1, 2, 3])
    if (
        min(args.jobs, args.judge_jobs, args.memory_jobs) < 1
        or args.retries < 0
        or len(seeds) != len(set(seeds))
    ):
        parser.error(
            "Use positive --jobs, --judge-jobs and --memory-jobs, nonnegative retries and distinct seeds"
        )
    if len(set(args.memory)) != len(args.memory):
        parser.error("Specify each memory method once")

    root = args.output / args.suite
    index = root / "batch.json"
    if args.resume and not index.exists():
        parser.error(f"No saved batch at {index}")
    settings = dict(
        suite=args.suite,
        seeds=seeds,
        model=args.model,
        memory="none" if args.memory == ["none"] else args.memory,
        effort="medium",
        judge_model=MODEL,
    )
    if args.memory != ["none"]:
        if not args.plan_only and (
            not args.tokenizer or not args.tokenizer.is_file() or args.memory_tokens < 1
        ):
            parser.error("Retrieval requires a local --tokenizer and positive --memory-tokens")
        settings["memory_tokens"] = args.memory_tokens
        settings["embedding_backend"] = args.embedding_backend
    if "reme" in args.memory:
        settings["reme_protocol"] = reme.PROTOCOL
    if "awm" in args.memory:
        settings["awm_protocol"] = awm.PROTOCOL
    if "mem0" in args.memory:
        settings["mem0_session_format"] = SESSION_FORMAT
    if "everos" in args.memory:
        settings["everos_protocol"] = PROTOCOL
    if index.exists():
        batch = json.loads(index.read_text(encoding="utf-8"))
        if batch["settings"] != settings:
            parser.error(f"Different batch settings in {root}. Choose a new --output.")
        streams = batch["streams"]
    else:
        if args.plans_from:
            source = json.loads((args.plans_from / "batch.json").read_text(encoding="utf-8"))
            if any(source["settings"][k] != settings[k] for k in ("suite", "seeds")):
                parser.error("Source plans must have the same suite and seeds")
            streams = source["streams"]
            for slug in streams:
                dest = root / "plans" / slug
                dest.mkdir(parents=True, exist_ok=True)
                for name in ("manifest.json", "questions.jsonl"):
                    shutil.copyfile(args.plans_from / "plans" / slug / name, dest / name)
        else:
            streams = freeze(root, args.suite, seeds, Controller(args.url), args.data)
        index.write_text(
            json.dumps(dict(settings=settings, streams=streams), indent=2), encoding="utf-8"
        )
    jobs = {
        slug if method == "none" else f"{method}/{slug}": (slug, method)
        for slug in streams
        for method in args.memory
    }
    if args.resume and args.resume not in jobs:
        parser.error(f"Unknown stream {args.resume!r} in {index}")
    pending = [
        job
        for name, job in jobs.items()
        if (not args.resume or name == args.resume)
        and not (root / "runs" / name / "cost.json").exists()
    ]
    print(f"{index} | {len(jobs)} runs, {len(pending)} scheduled", flush=True)
    if args.plan_only:
        return
    args.seeds = seeds
    monitor = Monitor(root, jobs, args)
    print(f"Status: {monitor.path}", flush=True)
    monitor.write("INITIALIZING")
    failed = []
    if pending:
        methods = {method for _, method in pending}
        limits = f"Concurrency | streams={args.jobs} | judge={args.judge_jobs}"
        if methods & {"mem0", "everos", "awm", "reme"}:
            limits += f" | memory LLM={args.memory_jobs}"
        print(limits)
        worker = partial(
            run_one,
            root=root,
            url=args.url,
            data=args.data,
            model=args.model,
            retries=args.retries,
            tokenizer=args.tokenizer,
            memory_tokens=args.memory_tokens,
            embedding_backend=args.embedding_backend,
        )
        # LoCoMo-Refined shares a judge client inside each process.
        try:
            os.environ["SILICONFLOW_API_KEY"] = judge_api_key()
            if "reme" in methods:
                os.environ[siliconflow.REME_KEY] = siliconflow.api_key("ReMe")
            if "awm" in methods:
                os.environ[siliconflow.AWM_KEY] = siliconflow.api_key("AWM")
            if "everos" in methods:
                os.environ[siliconflow.EVEROS_KEY] = siliconflow.api_key("EverOS")
            if "mem0" in methods:
                os.environ[siliconflow.MEM0_KEY] = siliconflow.api_key("Mem0")
            outcomes = run_parallel(
                worker,
                pending,
                args.jobs,
                args.plain or not sys.stdout.isatty(),
                completed=0 if args.resume else len(jobs) - len(pending),
                judge_jobs=args.judge_jobs,
                memory_jobs=args.memory_jobs,
                monitor=monitor,
            )
        except KeyboardInterrupt:
            monitor.reason = "Interrupted by Ctrl+C. Resume from saved checkpoints."
            monitor.write("PAUSED")
            raise SystemExit(130) from None
        except (Exception, SystemExit) as exc:
            monitor.reason = f"Batch stopped ({type(exc).__name__}). Check the launcher log."
            monitor.write("PAUSED")
            raise
        failed = [name for name, ok in outcomes if not ok]
    if not failed and args.resume and len(monitor.finished) < len(jobs):
        monitor.reason = "Selected stream complete. Other streams remain."
    monitor.write("COMPLETED" if len(monitor.finished) == len(jobs) else "PAUSED")
    report(root, list(jobs))
    if failed:
        print("Resume all paused streams by repeating the command, or append one option:")
        for name in failed:
            print(f"  --resume {name}   (logs in {root / 'runs' / name})")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
