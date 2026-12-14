"""Replay one frozen mixed stream, with an optional separate LoCoMo grading pass."""

import argparse
import json
import time
from pathlib import Path

from .agents.claude_code import check_result, run_claude, run_episode
from .environments import Controller
from .environments.controller import DEFAULT_URL
from .environments.session import tool_observations
from .evaluation.locomo import score
from .memories.recent import Recent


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
        json.dumps({**plan, **config, "memory": memory}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    buffer = Recent() if memory == "recent" else None
    predictions = run / "predictions.jsonl"
    rewards = []
    with (
        (run / "events.jsonl").open("w", encoding="utf-8") as log,
        predictions.open("w", encoding="utf-8") as answers,
    ):
        for position, event in enumerate(plan["events"]):
            kind = event["kind"]
            record = {"position": position, "kind": kind}
            started = time.monotonic()
            entries = buffer.search() if buffer and kind != "session" else []
            record["read_positions"] = [i for i, _ in entries]
            recalled = "\n\n".join(text for _, text in entries)

            if kind == "session":
                if buffer:
                    buffer.update(kind, position, event["text"])
                record.update(session=event["session"], written=bool(buffer))
            elif kind == "qa":
                result = run_claude(None, question=event["question"], memory=recalled, **config)
                check_result(result)
                prediction = dict(qa_id=event["qa_id"], predicted_answer=result["result"])
                print(json.dumps(prediction, ensure_ascii=False), file=answers, flush=True)
                record.update(qa_id=event["qa_id"], cli=result, written=False)
                print(f"QA {event['qa_id']} answered", flush=True)
            elif kind == "execution":
                path = run_episode(
                    controller,
                    event["index"],
                    run / "traces",
                    task=event["task"],
                    memory=recalled,
                    **config,
                )
                trace = json.loads(path.read_text(encoding="utf-8"))
                rewards.append(trace["reward"])
                record.update(
                    task=event["task"],
                    index=event["index"],
                    trace=path.relative_to(run).as_posix(),
                    reward=trace["reward"],
                    actions=len(trace["turns"]),
                    written=bool(buffer),
                )
                if buffer:
                    # Only the live request, actions and nonterminal tool observations.
                    visible = [trace["initial"]["messages"][-1]]
                    for turn in trace["turns"]:
                        visible.append(turn["action"])
                        visible.extend(tool_observations(turn))
                    buffer.update(kind, position, json.dumps(visible, ensure_ascii=False))
            else:
                raise ValueError(f"Unknown event kind {kind}")
            record["elapsed_s"] = round(time.monotonic() - started, 3)
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)

    print(f"Execution successes: {rewards.count(1)}/{len(rewards)}")
    if judge:
        scored = run / "scored.jsonl"
        score(manifest.with_name("questions.jsonl"), predictions, scored)
        scores = [
            json.loads(line)["llm_score"]
            for line in scored.read_text(encoding="utf-8").splitlines()
        ]
        print(f"LoCoMo correct: {scores.count(1)}/{len(scores)}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--memory", choices=["none", "recent"], required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--claude", default="claude")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--judge", action="store_true", help="Send QA for SiliconFlow grading")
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
