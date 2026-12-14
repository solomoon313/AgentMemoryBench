"""Run a frozen mixed stream with synchronous per-question LoCoMo grading."""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

from .agents.claude_code import check_result, run_claude, run_episode
from .environments import Controller
from .environments.controller import DEFAULT_URL
from .environments.session import tool_observations
from .evaluation.locomo import online_judge
from .memories.base import Memory, MemoryEvent, MemoryQuery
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
) -> Path:
    if memory != "none":
        raise ValueError(f"Unknown memory method {memory!r}. Available: none")
    bank: Memory = NoMemory()
    plan = json.loads(manifest.read_text(encoding="utf-8"))
    run = (
        output
        / plan["task"]
        / memory
        / f"seed-{plan['seed']}"
        / f"locomo-{plan['history']}-{time.time_ns()}"
    )
    run.mkdir(parents=True)
    print(f"Run: {run}", flush=True)
    config = dict(model=model, effort=effort, executable=executable, timeout=timeout)
    (run / "manifest.json").write_text(
        json.dumps(
            {**plan, **config, "memory": memory, "judge": judge}, ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    predictions = run / "predictions.jsonl"
    rewards = []
    qa_rewards = []
    with (
        online_judge(manifest.with_name("questions.jsonl")) if judge else nullcontext() as grade,
        (run / "scored.jsonl").open("w", encoding="utf-8") if judge else nullcontext() as scored,
        (run / "events.jsonl").open("w", encoding="utf-8") as log,
        predictions.open("w", encoding="utf-8") as answers,
    ):
        for position, event in enumerate(plan["events"]):
            kind = event["kind"]
            task = event.get("task", "locomo")
            record = {"position": position, "kind": kind, "read_positions": [], "written": False}
            started = time.monotonic()

            def recall(text: str) -> str:
                items = bank.search(MemoryQuery(position, task, text))
                record["read_positions"] = [p for item in items for p in item.source_positions]
                return "\n\n".join(item.content for item in items)

            if kind == "session":
                record["session"] = event["session"]
                messages = [{"role": "user", "content": event["text"]}]
            elif kind == "qa":
                question = event["question"]
                result = run_claude(None, question=question, memory=recall(question), **config)
                check_result(result)
                prediction = dict(qa_id=event["qa_id"], predicted_answer=result["result"])
                print(json.dumps(prediction, ensure_ascii=False), file=answers, flush=True)
                record.update(qa_id=event["qa_id"], cli=result)
                if grade:
                    grading_started = time.monotonic()
                    row = grade(prediction)
                    record["judge_elapsed_s"] = round(time.monotonic() - grading_started, 3)
                    record["reward"] = row["llm_score"]
                    qa_rewards.append(record["reward"])
                    print(json.dumps(row, ensure_ascii=False), file=scored, flush=True)
                    print(f"QA {event['qa_id']} | reward={record['reward']:g}", flush=True)
                else:
                    print(f"QA {event['qa_id']} | ungraded", flush=True)
                messages = [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": result["result"]},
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
            # Online feedback mirrors the score when available. B0 discards every event.
            bank.update(MemoryEvent(position, task, kind, messages, feedback=record.get("reward")))
            record["elapsed_s"] = round(time.monotonic() - started, 3)
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)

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
    )


if __name__ == "__main__":
    main()
