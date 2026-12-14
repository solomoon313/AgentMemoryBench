"""B1 adapts Self-StreamICL to all visible outcomes. SiliconFlow BGE-M3, no memory LLM."""

from ..base import MemoryEvent
from ..retrieval import RetrievalMemory


class StreamICL(RetrievalMemory):
    def units(self, event: MemoryEvent, text: str):
        # Index dialogues by their text, and QA/episodes by the original user request.
        yield event.messages[0]["content"], text, None
