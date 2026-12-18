"""Memory interface for one stream. The runner controls access and visible feedback."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol


def _add(total: int | None, amount: int | None) -> int | None:
    return None if total is None or amount is None else total + amount


@dataclass
class MemoryUsage:
    """Fresh per hook. Zero means unused, None means the method cannot observe it."""

    llm_calls: int | None = 0
    llm_input_tokens: int | None = 0
    llm_output_tokens: int | None = 0
    embedding_calls: int | None = 0
    embedding_tokens: int | None = 0
    rerank_calls: int = 0
    rerank_tokens: int = 0
    actual_writes: int | None = None
    snapshot_elapsed_s: float = 0.0

    def add_llm(self, input_tokens: int | None, output_tokens: int | None) -> None:
        self.llm_calls = _add(self.llm_calls, 1)
        self.llm_input_tokens = _add(self.llm_input_tokens, input_tokens)
        self.llm_output_tokens = _add(self.llm_output_tokens, output_tokens)

    def add_embedding(self, tokens: int | None) -> None:
        self.embedding_calls = _add(self.embedding_calls, 1)
        self.embedding_tokens = _add(self.embedding_tokens, tokens)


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
    chunk: int | None = None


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
    # Length of the final memory payload sent to the agent (Python characters).
    injected_chars: int = 0
    native_log: Path | None = None


class Memory(Protocol):
    """One instance shares history across tasks within a single stream."""

    def update(
        self, event: MemoryEvent, *, usage: MemoryUsage
    ) -> dict[str, int | float | None] | None:
        """Observe an event and optionally return method-specific numeric diagnostics."""
        ...


class SearchMemory(Memory, Protocol):
    def search(self, query: MemoryQuery, *, usage: MemoryUsage) -> list[MemoryItem]:
        """Return items from earlier events in the order to present to the agent."""
        ...


class SkillMemory(Memory, Protocol):
    """The CLI discovers skills directly in the stream workspace."""

    skills_dir: Path
