"""Chronological B2 passages without embedding, ranking or success filtering."""

from contextlib import nullcontext

from .base import MemoryItem
from .chunk_rag.memory import CHUNK_TOKENS, ChunkRAG
from .retrieval import history_label, history_text


class RecentContext(ChunkRAG):
    def __init__(self, encoder, budget):
        super().__init__(encoder)
        self.budget = budget

    def update(self, event, *, usage):
        label = history_label(event)
        before = len(self.entries)
        for _, text, chunk in self.units(event, history_text(event)):
            self.entries.append(dict(position=event.position, chunk=chunk, content=label + text))
        usage.actual_writes = len(self.entries) - before

    def search(self, query, *, usage):
        # Grow a tail window for short chunks. Avoid tokenizing the entire stream
        # or copying every earlier event into every replay probe.
        end = len(self.entries)
        while end and self.entries[end - 1]["position"] >= query.position:
            end -= 1
        size = self.budget // CHUNK_TOKENS + 1
        while size < end:
            text = "\n\n".join(e["content"] for e in self.entries[end - size : end])
            if len(self.encoder.encode(text, add_special_tokens=False).ids) > self.budget:
                break
            size *= 2
        return [
            MemoryItem(e["content"], (e["position"],), chunk=e["chunk"])
            for e in self.entries[max(0, end - size) : end]
        ]


def open_recent(ctx):
    bank = RecentContext(ctx.encoder, ctx.memory_tokens)
    for item in ctx.completed:
        bank.restore(item)
    return nullcontext(bank)
