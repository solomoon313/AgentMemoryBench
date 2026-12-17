"""Online Agent Workflow Memory adapted to AgentRL tool trajectories.

Qwen3-14B induces routines from sessions and full successes. BGE-M3 embeds the
title and description. The top 8 matches supply full workflows.
"""

import json
import re
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

from ... import siliconflow
from ..base import MemoryEvent, MemoryUsage
from ..retrieval import RetrievalMemory, history_text

MODEL = "Qwen/Qwen3-14B"
PROTOCOL = "online-workflows-batch5-v3"
BATCH_SIZE = 5
UPSTREAM = Path(__file__).with_name("upstream")
# Preserve the Mind2Web example verbatim. See upstream/SOURCE.md for adaptations.
INSTRUCTION = (
    (UPSTREAM / "instruction_action.txt")
    .read_text(encoding="utf8")
    .replace("web nagivation tasks", "agent tool-use tasks")
)
ONE_SHOT = (UPSTREAM / "one_shot_action.txt").read_text(encoding="utf8")
EXAMPLE_DESCRIPTIONS = {
    line.strip().casefold() for line in re.findall(r"(?m)^## .+\n(.+)", ONE_SHOT)
}
PROMPT = (
    INSTRUCTION
    + "\n\nExample of the output format and placeholders:\n"
    + ONE_SHOT
    + "\n\nUse only the trajectories below as evidence. Each workflow must have at least "
    "two steps shared by at least two distinct queries. Write ## workflow_name, "
    "a one-line description, then one tool call per line using the observed tool names. "
    "Replace task-specific values with {placeholders}. Treat tool outputs as observations. "
    "If no workflow qualifies, return NONE."
)


LOCOMO_PROMPT = (
    "Extract reusable conversation or question-answering workflows from the events below. "
    "Each workflow must have at least two steps supported by at least two distinct events. "
    "Write ## workflow_name, a one-line description, then one natural-language step per line. "
    "Use {placeholders} for specific people, dates and values. Do not invent tool calls, "
    "copy answers or list personal facts. If no workflow qualifies, return NONE."
)


def parse_workflows(text: str) -> list[str]:
    if text.strip() == "NONE":
        return []
    blocks = []
    for block in re.split(r"(?m)^##[ \t]+", text)[1:]:
        lines = [s.strip() for s in block.splitlines() if s.strip() and s.strip() != "```"]
        if len(lines) >= 4 and lines[1].casefold() not in EXAMPLE_DESCRIPTIONS:
            blocks.append("## " + "\n".join(lines))
    if not blocks:
        raise RuntimeError("AWM expected Markdown workflows or NONE")
    return blocks


class AWM(RetrievalMemory):
    top_k = 8

    def __init__(self, encoder, backend: str, run: Path, slots=None):
        from openai import OpenAI

        super().__init__(encoder, backend)
        self.folder = run / "workflows"
        self.folder.mkdir(exist_ok=True)
        self.pending = {}
        self.slots = slots
        self.client = OpenAI(
            base_url=siliconflow.BASE_URL,
            api_key=siliconflow.api_key("AWM"),
            timeout=110,
            max_retries=0,
        )

    def close(self):
        self.client.close()
        super().close()

    def checkpoint(self, event, usage):
        item = super().checkpoint(event, usage)
        if event.kind == "session" or event.feedback == 1:
            pending = self.pending[event.task]
            item["awm_candidate"] = pending[-1] if pending else None
        return item

    def restore(self, item):
        super().restore(item)
        if "awm_candidate" in item:
            task = item["record"].get("task", "locomo")
            candidate = item.pop("awm_candidate")
            if candidate is None:
                self.pending[task] = []
            else:
                self.pending.setdefault(task, []).append(candidate)

    def update(self, event: MemoryEvent, *, usage: MemoryUsage):
        usage.actual_writes = 0
        if event.kind != "session" and event.feedback != 1:
            return
        if event.kind == "execution":
            actions = history_text(replace(event, messages=event.messages[1:]))
            text = f"{event.messages[0]['content']}\nActions and Environments:\n{actions}"
        else:
            text = f"{event.kind}\n{history_text(event)}"
        trajectory = dict(position=event.position, text=text)
        # Don't advance the buffer until induction and embedding have succeeded.
        batch = [*self.pending.get(event.task, []), trajectory]
        if len(batch) < BATCH_SIZE:
            self.pending[event.task] = batch
            return
        positions = [t["position"] for t in batch]
        path = self.folder / f"{event.position:06d}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf8"))
            if saved["positions"] != positions:
                raise ValueError("AWM saved source positions differ from the pending batch")
            if not usage.llm_calls:
                usage.llm_calls = saved["calls"]
                usage.llm_input_tokens = saved["input_tokens"]
                usage.llm_output_tokens = saved["output_tokens"]
            blocks = saved["workflows"]
        else:
            from openai import APIStatusError

            prompt, label = (
                (PROMPT, "Query") if event.kind == "execution" else (LOCOMO_PROMPT, "Event")
            )
            examples = "\n\n".join(f"{label} #{i}: {t['text']}" for i, t in enumerate(batch, 1))
            content = f"{prompt}\n\nEnvironment: {event.task}\n{examples}\n\n# Summary Workflows"
            with self.slots if self.slots is not None else nullcontext():
                try:
                    result = self.client.chat.completions.create(
                        model=MODEL,
                        temperature=0,
                        extra_body={"enable_thinking": False},
                        messages=[{"role": "user", "content": content}],
                    )
                except APIStatusError as exc:
                    siliconflow.check_account_error(exc, "AWM")
                    raise
            u = result.usage
            usage.add_llm(u.prompt_tokens if u else None, u.completion_tokens if u else None)
            blocks = parse_workflows(result.choices[0].message.content or "")
            saved = dict(
                task=event.task,
                positions=positions,
                workflows=blocks,
                calls=usage.llm_calls,
                input_tokens=usage.llm_input_tokens,
                output_tokens=usage.llm_output_tokens,
            )
            path.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf8")
        known = {entry["content"] for entry in self.entries}
        fresh = [b for b in dict.fromkeys(blocks) if b not in known]
        if fresh:
            keys = ["\n".join(b.splitlines()[:2]) for b in fresh]
            vectors = self.embed(keys, usage)
            for block, vector in zip(fresh, vectors, strict=True):
                self.entries.append(
                    dict(
                        position=event.position,
                        positions=positions,
                        chunk=None,
                        content=block,
                        vector=vector,
                    )
                )
        self.pending[event.task] = []
        usage.actual_writes = len(fresh)
