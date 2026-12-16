"""Compare first-session extraction only. Each run starts from an empty Mem0 store."""

import argparse
import hashlib
import json
import os
import statistics
import time
from contextlib import closing
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from agentmemorybench import siliconflow
from agentmemorybench.environments.locomo import PUBLIC, load_histories
from agentmemorybench.memories.base import MemoryUsage
from agentmemorybench.memories.mem0.memory import MODEL, Mem0

INSTRUCTIONS = (
    "The user is an observer supplying a dated transcript of multiple speakers. "
    "Extract facts for each named speaker separately. Preserve speaker names, distinct "
    "preferences, plans and past events. Keep one subject per fact. Resolve relative "
    "dates against the transcript date when unambiguous, and retain explicit event dates. "
    "Do not attribute a speaker's statements to the observer or to another speaker."
)


def variants():
    text = load_histories()[6].sessions[1]
    source = next(
        row
        for row in map(
            json.loads, (PUBLIC / "conversations.jsonl").read_text(encoding="utf8").splitlines()
        )
        if row["conversation_idx"] == 6
    )
    session = source["sessions"][0]
    flat = [dict(role="user", content="[locomo session]\n" + text)]
    turns = [
        dict(
            role={"James": "user", "John": "assistant"}[msg["speaker"]],
            content=msg["speaker"] + ": " + msg["text"],
        )
        for msg in session["messages"]
    ]
    turns[0]["content"] = "[locomo session]\n" + session["date_time"] + "\n" + turns[0]["content"]
    assert "\n".join(m["content"] for m in turns) == flat[0]["content"]
    return {"A": (flat, None), "B": (turns, None), "C": (flat, INSTRUCTIONS)}


class MeasuredWrite(Mem0):
    def _extract(self, messages, response_format):
        content = messages[-1]["content"]
        before, sep, tail = content.rpartition("## Observation Date\n")
        observed, current = tail.split("\n\n## Current Date\n", 1)
        self.current = current.splitlines()[0]
        self.original_hash = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
        self.observed = self.session_date or observed
        if self.session_date:
            messages[-1]["content"] = (
                before + sep + self.observed + "\n\n## Current Date\n" + current
            )
        self.prompt_hash = hashlib.sha256(json.dumps(messages).encode()).hexdigest()
        start = time.monotonic()
        text = super()._extract(messages, response_format)
        self.seconds = round(time.monotonic() - start, 3)
        self.raw_facts = json.loads(text)["memory"]
        return text


class FirstWrite(MeasuredWrite):
    # No existing vectors can enter the prompt. No retrieval benchmarks use this class.
    def embed_batch(self, texts, memory_action=None):
        return [[1.0] + [0.0] * 1023 for _ in texts]


def trial(messages, prompt, session_date=None):
    with TemporaryDirectory() as folder, closing(FirstWrite(Path(folder), 0)) as bank:
        bank.usage = MemoryUsage()
        bank.session_date = session_date
        bank.embedding_error = None
        results = bank.db.add(
            messages, user_id="observer", prompt=prompt, metadata={"position": 0, "task": "locomo"}
        )["results"]
        return dict(
            model=MODEL,
            mem0=version("mem0ai"),
            temperature=0,
            enable_thinking=False,
            prompt_hash=bank.prompt_hash,
            original_hash=bank.original_hash,
            observation_date=bank.observed,
            current_date=bank.current,
            seconds=bank.seconds,
            input_tokens=bank.usage.llm_input_tokens,
            output_tokens=bank.usage.llm_output_tokens,
            raw=bank.raw_facts,
            facts=[m["memory"] for m in results],
        )


def run_trial(file, inputs):
    from mem0.exceptions import LLMError

    if not file.exists():
        if not os.getenv(siliconflow.MEM0_KEY):
            os.environ[siliconflow.MEM0_KEY] = siliconflow.api_key("Mem0")
        for attempt in range(6):
            try:
                row = trial(*inputs)
                break
            except LLMError as exc:
                if getattr(exc.__cause__, "status_code", None) != 429 or attempt == 5:
                    raise
                print(f"{file.stem} rate limited, waiting 65s", flush=True)
                time.sleep(65)
        file.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf8")
    row = json.loads(file.read_text(encoding="utf8"))
    print(
        file.stem,
        len(row["facts"]),
        row["input_tokens"],
        row["output_tokens"],
        row["seconds"],
        flush=True,
    )
    return row


def date_probe(output):
    histories = load_histories()
    for h, order in [(6, "DDDDD"), (0, "AD"), (1, "DA"), (2, "AD")]:
        text = histories[h].sessions[1]
        stamp = text.splitlines()[0].split(" on ")[1]
        date = datetime.strptime(stamp, "%d %B, %Y").date().isoformat()
        messages = [dict(role="user", content="[locomo session]\n" + text)]
        for i, k in enumerate(order, 1):
            name = f"D{i}" if h == 6 else f"history-{h}-{k}"
            run_trial(output / f"{name}.json", (messages, None, date if k == "D" else None))


def main():
    os.environ["MEM0_TELEMETRY"] = "False"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", action="store_true", help="D x5 and A/D on histories 0, 1, 2")
    parser.add_argument("--output", type=Path, default=Path("outputs/mem0-inputs"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.dates:
        return date_probe(args.output)
    inputs = variants()
    rows = {k: [] for k in inputs}
    for n, order in enumerate(["ABC", "BCA", "CAB", "ACB", "CBA"], 1):
        for k in order:
            file = args.output / f"{k}{n}.json"
            rows[k].append(run_trial(file, inputs[k]))
    for k, group in rows.items():
        counts = [len(r["facts"]) for r in group]
        print(
            k,
            "mean",
            statistics.mean(counts),
            "sample sd",
            round(statistics.stdev(counts), 2),
            "distinct prompts",
            len({r["prompt_hash"] for r in group}),
        )


if __name__ == "__main__":
    main()
