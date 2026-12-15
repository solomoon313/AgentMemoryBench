"""Run matched online streams, in order within each stream."""

import argparse
import csv
import json
import os
import shutil
from functools import partial
from multiprocessing import get_context
from pathlib import Path

from .environments import TASKS, Controller
from .environments.controller import DEFAULT_URL
from .environments.locomo import PUBLIC, load_histories
from .evaluation.locomo import MODEL, judge_api_key
from .memories.retrieval import ENDPOINTS
from .runner import DEFAULT_BUDGET, MEMORIES, run_stream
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
) -> tuple[str, bool]:
    name = slug if memory == "none" else f"{memory}/{slug}"
    for attempt in range(retries + 1):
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
                resume_dir=root / "runs" / name,
            )
            return name, True
        except Exception as exc:
            # Isolate a failed stream without discarding progress on the others.
            print(f"[{name}] attempt {attempt + 1}: {type(exc).__name__}: {exc}", flush=True)
            if isinstance(exc, ValueError):
                break
    return name, False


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
                embedding_tokens=cost["total"]["embedding_tokens"],
                retrieved_items=cost["total"].get("retrieved_items", 0),
                retrieved_tokens=cost["total"].get("retrieved_tokens", 0),
                injected_items=cost["total"].get("injected_items", 0),
                truncated_tokens=cost["total"].get("truncated_tokens", 0),
                truncation_rate=cost.get("truncation_rate", 0),
                injected_tokens=cost["total"]["injected_tokens"],
                writes=cost["total"]["actual_writes"],
                actions=cost["total"]["action_count"],
                judge_calls=cost["total"]["judge_calls"],
                wall_elapsed_s=cost["wall_elapsed_s"],
            )
        )
    path = root / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        fields = (
            "stream status qa qa_correct qa_accuracy execution successes success_rate "
            "agent_tokens embedding_tokens retrieved_items retrieved_tokens injected_items "
            "injected_tokens truncated_tokens truncation_rate writes actions judge_calls wall_elapsed_s"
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
    parser.add_argument("--memory", choices=MEMORIES, nargs="+", default=["none"])
    parser.add_argument("--memory-tokens", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--embedding-backend", choices=ENDPOINTS, default="local")
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--plans-from", type=Path, help="Existing suite directory with batch.json")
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
    if len(set(args.memory)) != len(args.memory):
        parser.error("Specify each memory method once")

    root = args.output / args.suite
    index = root / "batch.json"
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
    pending = [
        job for name, job in jobs.items() if not (root / "runs" / name / "cost.json").exists()
    ]
    print(f"{index} | {len(jobs)} runs, {len(pending)} remaining", flush=True)
    if args.plan_only:
        return
    failed = []
    if pending:
        os.environ["SILICONFLOW_API_KEY"] = judge_api_key()
        worker = partial(
            run_one,
            root=root,
            url=args.url,
            model=args.model,
            retries=args.retries,
            tokenizer=args.tokenizer,
            memory_tokens=args.memory_tokens,
            embedding_backend=args.embedding_backend,
        )
        # LoCoMo-Refined shares a judge client inside each process.
        with get_context("spawn").Pool(min(args.jobs, len(pending))) as pool:
            for slug, ok in pool.starmap(worker, pending, chunksize=1):
                if not ok:
                    failed.append(slug)
    report(root, list(jobs))
    if failed:
        raise SystemExit("Incomplete streams: " + ", ".join(failed))


if __name__ == "__main__":
    main()
