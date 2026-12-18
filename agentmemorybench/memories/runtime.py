"""Open one isolated memory bank and restore its stream state."""

import json
import os
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path

from .. import siliconflow
from .mem0 import memory as mem0
from .no_memory.memory import NoMemory


@dataclass
class StreamContext:
    run: Path
    completed: list
    encoder: object
    backend: str
    slots: object
    plan: dict
    data: Path
    memory_tokens: int

    def conversation(self):
        with (self.data / "conversations.jsonl").open(encoding="utf8") as file:
            return next(
                row
                for row in map(json.loads, file)
                if row["conversation_idx"] == self.plan["history"]
            )

    def workspace(self, factory, **kwargs):
        return closing(
            factory(
                self.run,
                len(self.completed),
                self.slots,
                self.conversation(),
                self.plan["events"],
                **kwargs,
            )
        )

    def index(self, factory, *args):
        if self.backend == "siliconflow":
            os.environ["SILICONFLOW_API_KEY"] = siliconflow.api_key("Embedding")
        bank = factory(self.encoder, self.backend, *args)
        for item in self.completed:
            bank.restore(item)
        return closing(bank)


def open_none(ctx):
    return nullcontext(NoMemory())


def open_mem0(ctx):
    sessions = mem0.session_inputs(ctx.conversation())
    for event in ctx.plan["events"]:
        if event["kind"] == "session" and event["text"] not in sessions:
            raise ValueError(f"LoCoMo session {event['session']} differs from the frozen plan")
    return closing(mem0.Mem0(ctx.run, len(ctx.completed), ctx.slots, sessions=sessions))
