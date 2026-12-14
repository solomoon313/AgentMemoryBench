"""No Memory uses no memory model, embedding service or persistent storage."""

from ..base import Memory, MemoryEvent, MemoryItem, MemoryQuery


class NoMemory(Memory):
    """Leave the current episode's tool context to the agent and retain nothing."""

    def search(self, query: MemoryQuery) -> list[MemoryItem]:
        return []

    def update(self, event: MemoryEvent) -> None:
        pass
