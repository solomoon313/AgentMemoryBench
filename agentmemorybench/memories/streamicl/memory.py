"""B1 uses BGE-M3 on sessions and successful examples. No memory LLM."""

from ..base import MemoryEvent, MemoryUsage
from ..retrieval import RetrievalMemory


class StreamICL(RetrievalMemory):
    top_k = 4

    def update(self, event: MemoryEvent, *, usage: MemoryUsage) -> None:
        if event.kind != "session" and event.feedback != 1:
            usage.actual_writes = 0
            return
        super().update(event, usage=usage)

    def units(self, event: MemoryEvent, text: str):
        # Index dialogues by their text, and QA/episodes by the original user request.
        yield event.messages[0]["content"], text, None
