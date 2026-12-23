"""Run a frozen mixed stream with synchronous per-question LoCoMo grading."""

import argparse
import json
import time
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from .checkpoints import load_completed
from .environments import Controller
from .environments.controller import DEFAULT_URL
from .environments.locomo import PUBLIC
from .evaluation.efficiency import summarize
from .evaluation.locomo import MODEL as JUDGE_MODEL
from .evaluation.locomo import online_judge
from .execution.event import Event
from .execution.retry import StreamPaused, run_stage
from .memories import retrieval
from .memories.budget import DEFAULT_BUDGET
from .memories.registry import MEMORIES, METHODS, settings_for
from .memories.runtime import StreamContext
from .snapshots import Snapshots


def run_stream(
    manifest: Path,
    output: Path,
    controller: Controller,
    *,
    model: str,
    memory: str,
    effort: str = "medium",
    executable: str = "claude",
    timeout: float = 600,
    judge: bool = False,
    tokenizer: Path | None = None,
    memory_tokens: int = DEFAULT_BUDGET,
    embedding_backend: str = "local",
    resume_dir: Path | None = None,
    retries: int = 0,
    progress: Callable[..., None] | None = None,
    global_pause=None,
    judge_slots=None,
    memory_slots=None,
    data: Path = PUBLIC,
) -> Path:
    memory_settings = settings_for(memory, tokenizer, memory_tokens, embedding_backend)
    method = METHODS[memory]
    encoder = None
    if tokenizer and method.access != "skill":
        from tokenizers import Tokenizer

        encoder = Tokenizer.from_file(str(tokenizer))
        encoder.no_padding()
        encoder.no_truncation()
    plan = json.loads(manifest.read_text(encoding="utf-8"))
    run = resume_dir or (
        output
        / plan["task"]
        / memory
        / f"seed-{plan['seed']}"
        / f"locomo-{plan['history']}-{time.time_ns()}"
    )
    run.mkdir(parents=True, exist_ok=resume_dir is not None)
    config = dict(model=model, effort=effort, executable=executable, timeout=timeout)
    settings = dict(
        memory=memory,
        judge=judge,
        judge_model=JUDGE_MODEL if judge else None,
        tokenizer=str(tokenizer) if tokenizer else None,
    )
    questions = manifest.with_name("questions.jsonl")
    spec = {**plan, **config, **settings, **memory_settings}
    completed = load_completed(run, spec, questions, resume_dir is not None)
    if completed is None:
        return run
    checkpoints = run / "checkpoints" if resume_dir is not None else None
    snapshots = Snapshots(run) if checkpoints else None
    if snapshots:
        # Replay committed boundaries before opening a bank that consumes its entries.
        for item in completed:
            snapshots.record(item)
    total_events = len(plan["events"])
    print(f"Run: {run} | saved events {len(completed)}/{total_events}", flush=True)
    if progress:
        progress(len(completed), total_events, "Ready", (item["record"] for item in completed))

    predictions = run / "predictions.jsonl"
    rewards = []
    qa_rewards = []
    costs = []
    with (
        online_judge(questions, judge_slots=judge_slots, global_pause=global_pause)
        if judge
        else nullcontext() as grade,
        method.open(
            StreamContext(
                run, completed, encoder, embedding_backend, memory_slots, spec, data, memory_tokens
            )
        ) as bank,
        (run / "scored.jsonl").open("w", encoding="utf-8") if judge else nullcontext() as scored,
        (run / "events.jsonl").open("w", encoding="utf-8") as log,
        predictions.open("w", encoding="utf-8") as answers,
    ):

        def publish(record):
            kind = record["kind"]
            if kind == "qa" and judge:
                qa_rewards.append(record["reward"])
            elif kind == "execution":
                rewards.append(record["reward"])
            costs.append({"kind": kind, "cost": record["cost"]})
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)

        # Recreate JSONL views from committed events. OSS needs no append support.
        for item in completed:
            record = item["record"]
            if record["kind"] == "qa":
                prediction = dict(qa_id=record["qa_id"], predicted_answer=record["cli"]["result"])
                print(json.dumps(prediction, ensure_ascii=False), file=answers)
                if judge:
                    print(json.dumps(item["score"], ensure_ascii=False), file=scored)
            publish(record)

        prior_wall = completed[-1]["wall_s"] if completed else 0.0
        stream_started = time.monotonic() - prior_wall
        for position in range(len(completed), total_events):
            event = plan["events"][position]
            if global_pause is not None and global_pause.is_set():
                raise StreamPaused
            stage = partial(
                run_stage,
                position=position,
                total_events=total_events,
                progress=progress,
                retries=retries,
                global_pause=global_pause,
            )
            current = Event(position, event, checkpoints, stage)
            recall = None
            agent = config
            if method.access == "skill":
                if current.kind in ("qa", "execution"):
                    agent = {**config, "skills_dir": bank.skills_dir}
            else:
                recall = partial(
                    current.recall,
                    bank=bank,
                    encoder=encoder,
                    budget=memory_tokens,
                    recent=method.access == "recent",
                )
            current.prepare(
                recall,
                agent,
                controller,
                run,
                grade,
                answers,
                persist=memory != "none",
                first=position == len(completed),
            )
            stream_started -= current.carried_s
            record = current.record
            kind = event["kind"]
            if kind == "qa":
                if grade:
                    print(json.dumps(current.score, ensure_ascii=False), file=scored, flush=True)
                result = f"reward={record['reward']:g}" if judge else "ungraded"
                print(f"QA {event['qa_id']} | {result}", flush=True)
            item = current.commit(bank, stream_started)
            if snapshots:
                snapshots.record(item)
            publish(record)
            if checkpoints:
                print(
                    f"[{memory}/{plan['task']}/seed-{plan['seed']}/locomo-{plan['history']}] "
                    f"{position + 1}/{total_events} {kind}",
                    flush=True,
                )
            if progress:
                progress(position + 1, total_events, "Saved", [record])

        wall_elapsed = time.monotonic() - stream_started
    report = summarize(costs)
    report["wall_elapsed_s"] = round(wall_elapsed, 6)
    report["qa_correct"] = qa_rewards.count(1) if judge else None
    report["execution_successes"] = rewards.count(1)
    (run / "cost.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Cost: {run / 'cost.json'}")
    total = report["total"]
    if total:
        print(
            f"Stream: {wall_elapsed:.2f}s | agent tokens={total['agent_tokens']} | "
            f"memory LLM tokens={total['memory_llm_tokens']} | "
            f"embedding tokens={total['embedding_tokens']} | rerank tokens={total['rerank_tokens']} | "
            f"judge calls={total['judge_calls']}"
        )
    print(f"Execution successes: {rewards.count(1)}/{len(rewards)}")
    if judge:
        print(f"LoCoMo correct: {qa_rewards.count(1)}/{len(qa_rewards)}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--memory", required=True, choices=MEMORIES)
    parser.add_argument("--memory-tokens", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--embedding-backend", choices=retrieval.ENDPOINTS, default="local")
    parser.add_argument("--output", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--claude", default="claude")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--judge", action="store_true", help="Grade each QA before the next event")
    parser.add_argument("--data", type=Path, default=PUBLIC)
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer.json for memory payloads")
    parser.add_argument("--resume-dir", type=Path, help="Fixed directory for a resumable run")
    parser.add_argument("--retries", type=int, default=5, help="Extra attempts per failed stage")
    args = parser.parse_args()
    if args.retries < 0:
        parser.error("--retries must be nonnegative")
    run_stream(
        args.manifest,
        args.output,
        Controller(args.url),
        model=args.model,
        memory=args.memory,
        effort=args.effort,
        executable=args.claude,
        timeout=args.timeout,
        judge=args.judge,
        tokenizer=args.tokenizer,
        data=args.data,
        memory_tokens=args.memory_tokens,
        embedding_backend=args.embedding_backend,
        resume_dir=args.resume_dir,
        retries=args.retries,
    )


if __name__ == "__main__":
    main()
