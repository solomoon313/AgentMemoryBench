"""A diagnostic buffer for testing visibility across episodes, not a paper baseline."""

from dataclasses import dataclass, field


@dataclass
class Recent:
    entries: dict[str, tuple[int, str]] = field(default_factory=dict)

    def update(self, kind: str, position: int, text: str) -> None:
        self.entries[kind] = (position, text)

    def search(self) -> list[tuple[int, str]]:
        return sorted(self.entries.values())
