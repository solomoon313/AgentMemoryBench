"""No Memory uses no memory model, embedding service or persistent storage."""

from ..base import Memory, MemoryEvent, MemoryItem, MemoryQuery, MemoryUsage


class NoMemory(Memory):
    """Leave the current episode's tool context to the agent and retain nothing."""

    def search(self, query: MemoryQuery, *, usage: MemoryUsage | None = None) -> list[MemoryItem]:
        return []

    def update(self, event: MemoryEvent, *, usage: MemoryUsage | None = None) -> None:
        if usage is not None:
            usage.actual_writes = 0
