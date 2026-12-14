"""Freeze and run independent No Memory streams, in order within each stream."""

import argparse
import csv
import json
import os
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from .environments import TASKS, Controller
from .environments.controller import DEFAULT_URL
from .environments.locomo import PUBLIC, load_histories
from .evaluation.locomo import MODEL, judge_api_key
from .runner import run_stream
from .scenarios.mixed_stream import DOMAINS, assignments, write_plan


def freeze(root: Path, suite: str, seeds: list[int], controller: Controller, data: Path):
    histories = load_histories(data)
    if suite == "smoke":
        tasks, users = ("db", "os"), (6,)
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


def run_one(slug: str, *, root: Path, url: str, model: str, retries: int) -> tuple[str, bool]:
    for attempt in range(retries + 1):
        try:
            run_stream(
                root / "plans" / slug / "manifest.json",
                root / "runs",
                Controller(url),
                model=model,
                memory="none",
                judge=True,
                resume_dir=root / "runs" / slug,
            )
            return slug, True
        except Exception as exc:
            # Isolate a failed stream without discarding progress on the others.
            print(f"[{slug}] attempt {attempt + 1}: {type(exc).__name__}: {exc}", flush=True)
            if isinstance(exc, ValueError):
                break
    return slug, False


def report(root: Path, streams: list[str]):
    rows = []
    for slug in streams:
        path = root / "runs" / slug / "cost.json"
        if not path.exists():
            rows.append(dict(stream=slug, status="incomplete"))
            continue
        cost = json.loads(path.read_text(encoding="utf-8"))
        qa = cost["by_kind"]["qa"]["count"]
        execution = cost["by_kind"]["execution"]["count"]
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
                agent_tokens=cost["total"]["agent_tokens"],
                actions=cost["total"]["action_count"],
                judge_calls=cost["total"]["judge_calls"],
                wall_elapsed_s=cost["wall_elapsed_s"],
            )
        )
    path = root / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        fields = (
            "stream status qa qa_correct qa_accuracy execution successes success_rate "
            "agent_tokens actions judge_calls wall_elapsed_s"
        ).split()
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{sum(r['status'] == 'complete' for r in rows)}/{len(rows)} complete | {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["smoke", "controlled", "ms-all"])
    parser.add_argument("--output", type=Path, default=Path("outputs/b0"))
    parser.add_argument("--model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--data", type=Path, default=PUBLIC)
    parser.add_argument("--jobs", type=int, default=2, help="Maximum simultaneous streams")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument(
        "--retries", type=int, default=1, help="Extra attempts per interrupted stream"
    )
    parser.add_argument("--plan-only", action="store_true", help="Freeze plans without model calls")
    args = parser.parse_args()
    seeds = args.seeds or ([1] if args.suite == "smoke" else [1, 2, 3])
    if args.jobs < 1 or args.retries < 0 or len(seeds) != len(set(seeds)):
        parser.error("Use positive jobs, nonnegative retries and distinct seeds")

    root = args.output / args.suite
    index = root / "batch.json"
    settings = dict(
        suite=args.suite,
        seeds=seeds,
        model=args.model,
        memory="none",
        effort="medium",
        judge_model=MODEL,
    )
    if index.exists():
        batch = json.loads(index.read_text(encoding="utf-8"))
        if batch["settings"] != settings:
            parser.error(f"Different batch settings in {root}. Choose a new --output.")
        streams = batch["streams"]
    else:
        streams = freeze(root, args.suite, seeds, Controller(args.url), args.data)
        index.write_text(
            json.dumps(dict(settings=settings, streams=streams), indent=2), encoding="utf-8"
        )
    pending = [s for s in streams if not (root / "runs" / s / "cost.json").exists()]
    print(f"{index} | {len(streams)} streams, {len(pending)} remaining", flush=True)
    if args.plan_only:
        return
    failed = []
    if pending:
        os.environ["SILICONFLOW_API_KEY"] = judge_api_key()
        worker = partial(run_one, root=root, url=args.url, model=args.model, retries=args.retries)
        # LoCoMo-Refined shares a judge client inside each process.
        with get_context("spawn").Pool(min(args.jobs, len(pending))) as pool:
            for slug, ok in pool.imap_unordered(worker, pending):
                if not ok:
                    failed.append(slug)
    report(root, streams)
    if failed:
        raise SystemExit("Incomplete streams: " + ", ".join(failed))


if __name__ == "__main__":
    main()
