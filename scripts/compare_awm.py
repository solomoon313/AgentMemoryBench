"""Compare AWM induction on one frozen development stream, without replaying tasks."""

import argparse
import json
import time
from pathlib import Path

from agentmemorybench import siliconflow
from agentmemorybench.memories.awm.memory import MODEL, PROTOCOL, candidate, induce
from agentmemorybench.memories.base import MemoryEvent, MemoryUsage
from agentmemorybench.tracing.episode import execution_messages


def candidates(run, limit):
    events = json.loads((run / "manifest.json").read_bytes())["events"]
    selected = []
    with (run / "events.jsonl").open(encoding="utf8") as log:
        for i, line in enumerate(log):
            row = json.loads(line)
            event = events[i]
            kind = event["kind"]
            if row["position"] != i or row["kind"] != kind:
                raise ValueError(f"Event/manifest mismatch at {i}")
            if kind == "session":
                messages = [dict(role="user", content=event["text"])]
            elif kind == "qa":
                messages = [
                    dict(role="user", content=event["question"]),
                    dict(role="assistant", content=row["cli"]["result"]),
                ]
            else:
                messages, _ = execution_messages(json.loads((run / row["trace"]).read_bytes()))
            entry = candidate(
                MemoryEvent(i, event.get("task", "locomo"), kind, messages, row.get("reward"))
            )
            if entry:
                selected.append(entry)
                if len(selected) == limit:
                    break
    return selected


def compare(client, entries):
    for size in (5, 10):
        seen = set()
        first = None
        empty = 0
        usage = MemoryUsage()
        start = time.monotonic()
        for i in range(0, len(entries), size):
            batch = entries[i : i + size]
            workflows = induce(client, batch, usage)
            positions = [e["position"] for e in batch]
            empty += not workflows
            seen.update(workflows)
            if workflows and first is None:
                first = positions[-1]
            yield dict(size=size, positions=positions, workflows=workflows)
        yield dict(
            size=size,
            calls=usage.llm_calls,
            none_rate=empty / usage.llm_calls,
            unique_workflows=len(seen),
            first_induction_with_output_at=first,
            input_tokens=usage.llm_input_tokens,
            output_tokens=usage.llm_output_tokens,
            elapsed_s=round(time.monotonic() - start, 3),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", type=Path, help="Development run containing manifest.json and events.jsonl"
    )
    parser.add_argument("--limit", type=int, default=20, help="Eligible events, multiple of ten")
    parser.add_argument(
        "--execute", action="store_true", help="Send events to SiliconFlow for paid induction"
    )
    args = parser.parse_args()
    if args.limit < 10 or args.limit % 10:
        parser.error("--limit must be a positive multiple of ten")
    entries = candidates(args.run, args.limit)
    if len(entries) != args.limit:
        parser.error(
            f"Only {len(entries)} eligible events. Choose a smaller limit or a longer stream."
        )
    print(
        json.dumps(
            dict(
                protocol=PROTOCOL,
                model=MODEL,
                eligible=len(entries),
                planned_calls=len(entries) * 3 // 10,
                execute=args.execute,
            )
        ),
        flush=True,
    )
    if not args.execute:
        return
    from openai import OpenAI

    with OpenAI(
        base_url=siliconflow.BASE_URL,
        api_key=siliconflow.api_key("AWM"),
        timeout=110,
        max_retries=0,
    ) as client:
        for row in compare(client, entries):
            print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
