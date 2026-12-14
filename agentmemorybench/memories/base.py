"""Memory interface for one stream. The runner controls access and visible feedback."""

from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class MemoryQuery:
    """Current question or live task request, before adding examples or recalled history."""

    position: int
    task: str
    text: str


@dataclass(frozen=True)
class MemoryItem:
    """One retrieved passage. Source positions and retrieval score are for logging."""

    content: str
    source_positions: tuple[int, ...] = ()
    score: float | None = None


@dataclass(frozen=True)
class MemoryEvent:
    """One update opportunity at a zero-based stream position.

    For LoCoMo, messages contain the dated dialogue (session) or the question
    and agent prediction (qa). For execution, they contain the live request,
    agent actions and visible tool observations in order.

    Feedback is the signal the protocol permits the method to see. None means
    no feedback was supplied. True rewards, references and judge details stay
    with the evaluator.
    """

    position: int
    task: str
    kind: Literal["session", "qa", "execution"]
    messages: list[dict[str, Any]]
    feedback: float | None = None


class Memory(Protocol):
    """One instance shares history across tasks within a single stream."""

    def search(self, query: MemoryQuery) -> list[MemoryItem]:
        """Return items from earlier events in the order to present to the agent."""
        ...

    def update(self, event: MemoryEvent) -> None:
        """Observe an event, including failed attempts. The method decides what to retain."""
        ...
