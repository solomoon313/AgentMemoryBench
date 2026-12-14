"""Run a frozen mixed stream with synchronous per-question LoCoMo grading."""

import argparse
import json
import time
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

from .agents.claude_code import check_result, run_claude, run_episode
from .environments import Controller
from .environments.controller import DEFAULT_URL
from .environments.session import tool_observations
from .evaluation.efficiency import event_cost, summarize
from .evaluation.locomo import MODEL as JUDGE_MODEL
from .evaluation.locomo import online_judge
from .memories.base import Memory, MemoryEvent, MemoryQuery, MemoryUsage
from .memories.no_memory.memory import NoMemory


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
    resume_dir: Path | None = None,
) -> Path:
    if memory != "none":
        raise ValueError(f"Unknown memory method {memory!r}. Available: none")
    bank: Memory = NoMemory()
    encoder = None
    if tokenizer:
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
    saved = run / "manifest.json"
    spec = {**plan, **config, **settings}
    checkpoints = run / "checkpoints"
    completed = []
    if resume_dir is not None:
        if judge:
            spec["references_sha256"] = sha256(questions.read_bytes()).hexdigest()
        if saved.exists():
            if json.loads(saved.read_text(encoding="utf-8")) != spec:
                raise ValueError(f"Different plan or run settings in {run}")
            if (run / "cost.json").exists():
                print(f"Already complete: {run}", flush=True)
                return run
        checkpoints.mkdir(exist_ok=True)
        # Only B0 is stateless. Restoring later methods also requires their memory state.
        for i, path in enumerate(sorted(checkpoints.glob("*.done.json"))):
            item = json.loads(path.read_text(encoding="utf-8"))
            if item["record"]["position"] != i:
                raise ValueError(f"Missing checkpoint at position {i} in {run}")
            completed.append(item)
    if not saved.exists():
        saved.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Run: {run} | saved events {len(completed)}/{len(plan['events'])}", flush=True)
    predictions = run / "predictions.jsonl"
    rewards = []
    qa_rewards = []
    costs = []
    with (
        online_judge(questions) if judge else nullcontext() as grade,
        (run / "scored.jsonl").open("w", encoding="utf-8") if judge else nullcontext() as scored,
        (run / "events.jsonl").open("w", encoding="utf-8") as log,
        predictions.open("w", encoding="utf-8") as answers,
    ):
        # Recreate the JSONL views from closed checkpoint files. OSS needs no append support.
        prior_wall = 0.0
        for item in completed:
            record = item["record"]
            prior_wall = item["wall_s"]
            kind = record["kind"]
            if kind == "qa":
                prediction = dict(qa_id=record["qa_id"], predicted_answer=record["cli"]["result"])
                print(json.dumps(prediction, ensure_ascii=False), file=answers)
                if judge:
                    print(json.dumps(item["score"], ensure_ascii=False), file=scored)
                    qa_rewards.append(record["reward"])
            elif kind == "execution":
                rewards.append(record["reward"])
            costs.append({"kind": kind, "cost": record["cost"]})
            print(json.dumps(record, ensure_ascii=False), file=log)
        stream_started = time.monotonic() - prior_wall
        for position, event in enumerate(plan["events"]):
            if position < len(completed):
                continue
            kind = event["kind"]
            task = event.get("task", "locomo")
            record = {"position": position, "kind": kind, "read_positions": []}
            cli = None
            row = None
            search, update = MemoryUsage(), MemoryUsage()
            grading = dict(judge_calls=0, judge_input_tokens=0, judge_output_tokens=0)
            started = time.monotonic()

            def recall(text: str) -> str:
                before = time.monotonic()
                items = bank.search(MemoryQuery(position, task, text), usage=search)
                record["search_elapsed_s"] = round(time.monotonic() - before, 6)
                record["read_positions"] = [p for item in items for p in item.source_positions]
                record["retrieved_items"] = len(items)
                payload = "\n\n".join(item.content for item in items)
                if payload:
                    record["injected_tokens"] = (
                        len(encoder.encode(payload, add_special_tokens=False).ids)
                        if encoder
                        else None
                    )
                return payload

            if kind == "session":
                record["session"] = event["session"]
                messages = [{"role": "user", "content": event["text"]}]
            elif kind == "qa":
                question = event["question"]
                pending = checkpoints / f"{position:06d}.answer.json"
                if resume_dir is not None and pending.exists():
                    answer = json.loads(pending.read_text(encoding="utf-8"))
                    record = answer["record"]
                    cli = record["cli"]
                    search = MemoryUsage(**answer["search"])
                    started -= answer["elapsed_s"]
                    stream_started -= answer["elapsed_s"]
                    print(f"Restored prediction: {event['qa_id']}", flush=True)
                else:
                    cli = run_claude(None, question=question, memory=recall(question), **config)
                    check_result(cli)
                    record.update(qa_id=event["qa_id"], cli=cli)
                    if resume_dir is not None and judge:
                        answer = dict(
                            record=record, search=vars(search), elapsed_s=time.monotonic() - started
                        )
                        pending.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
                prediction = dict(qa_id=event["qa_id"], predicted_answer=cli["result"])
                print(json.dumps(prediction, ensure_ascii=False), file=answers, flush=True)
                if grade:
                    grading_started = time.monotonic()
                    row = grade(prediction, usage=grading)
                    record["judge_elapsed_s"] = round(time.monotonic() - grading_started, 6)
                    record["reward"] = row["llm_score"]
                    qa_rewards.append(record["reward"])
                    print(json.dumps(row, ensure_ascii=False), file=scored, flush=True)
                    print(f"QA {event['qa_id']} | reward={record['reward']:g}", flush=True)
                else:
                    print(f"QA {event['qa_id']} | ungraded", flush=True)
                messages = [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": cli["result"]},
                ]
            elif kind == "execution":
                path = run_episode(
                    controller,
                    event["index"],
                    run / "traces",
                    task=task,
                    memory=recall,
                    **config,
                )
                trace = json.loads(path.read_text(encoding="utf-8"))
                cli = trace["cli"]
                rewards.append(trace["reward"])
                record.update(
                    task=task,
                    index=event["index"],
                    trace=path.relative_to(run).as_posix(),
                    reward=trace["reward"],
                    actions=len(trace["turns"]),
                )
                messages = [trace["initial"]["messages"][-1]]
                for turn in trace["turns"]:
                    messages.append(turn["action"])
                    messages.extend(tool_observations(turn))
            else:
                raise ValueError(f"Unknown event kind {kind}")
            observation = MemoryEvent(position, task, kind, messages, feedback=record.get("reward"))
            before = time.monotonic()
            bank.update(observation, usage=update)
            record["update_elapsed_s"] = round(time.monotonic() - before, 6)
            record["written"] = (
                bool(update.actual_writes) if update.actual_writes is not None else None
            )
            record["elapsed_s"] = round(time.monotonic() - started, 6)
            record["cost"] = event_cost(record, cli, search, update, grading)
            if resume_dir is not None:
                item = dict(record=record, score=row, wall_s=time.monotonic() - stream_started)
                (checkpoints / f"{position:06d}.done.json").write_text(
                    json.dumps(item, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"[{plan['task']}/seed-{plan['seed']}/locomo-{plan['history']}] "
                    f"{position + 1}/{len(plan['events'])} {kind}",
                    flush=True,
                )
            costs.append({"kind": kind, "cost": record["cost"]})
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)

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
            f"embedding tokens={total['embedding_tokens']} | judge calls={total['judge_calls']}"
        )
    print(f"Execution successes: {rewards.count(1)}/{len(rewards)}")
    if judge:
        print(f"LoCoMo correct: {qa_rewards.count(1)}/{len(qa_rewards)}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--memory", required=True, help="Memory method (available: none)")
    parser.add_argument("--output", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--claude", default="claude")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--judge", action="store_true", help="Grade each QA before the next event")
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer.json for memory payloads")
    parser.add_argument("--resume-dir", type=Path, help="Fixed directory for a resumable B0 run")
    args = parser.parse_args()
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
        resume_dir=args.resume_dir,
    )


if __name__ == "__main__":
    main()
