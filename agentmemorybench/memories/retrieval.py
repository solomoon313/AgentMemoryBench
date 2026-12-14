"""Shared online dense retrieval. Only agent-visible history enters this index."""

import math
import os
from functools import cached_property
from operator import mul

from .base import MemoryEvent, MemoryItem, MemoryQuery, MemoryUsage

BASE_URL = "https://api.siliconflow.cn/v1"
MODEL = "BAAI/bge-m3"
TOP_K = 8


def history_text(event: MemoryEvent) -> str:
    if event.kind == "session":
        return event.messages[0]["content"]
    lines = []
    for message in event.messages:
        if message.get("content"):
            lines.append(f"{message['role']}: {message['content']}")
        for call in message.get("tool_calls", []):
            fn = call["function"]
            lines.append(f"assistant: {fn['name']}({fn['arguments']})")
    return "\n".join(lines)


class RetrievalMemory:
    """One cosine index per stream shared by all domains."""

    def __init__(self, encoder, budget: int):
        self.encoder = encoder
        self.budget = budget
        self.entries = []

    def units(self, event: MemoryEvent, text: str):
        """Yield (embedding key, payload, optional chunk number)."""
        raise NotImplementedError

    @cached_property
    def api(self):
        from openai import OpenAI

        return OpenAI(base_url=BASE_URL, api_key=os.environ["SILICONFLOW_API_KEY"], timeout=60)

    def embed(self, texts: list[str], usage: MemoryUsage) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), 8):
            batch = texts[start : start + 8]
            response = self.api.embeddings.create(model=MODEL, input=batch, encoding_format="float")
            usage.add_embedding(response.usage.prompt_tokens if response.usage else None)
            rows = sorted(response.data, key=lambda row: row.index)
            if [row.index for row in rows] != list(range(len(batch))):
                raise ValueError("Embedding response does not match the submitted texts")
            for row in rows:
                norm = math.hypot(*row.embedding)
                if not norm or not math.isfinite(norm):
                    raise ValueError("Invalid embedding norm")
                vectors.append([x / norm for x in row.embedding])
        return vectors

    def update(self, event: MemoryEvent, *, usage: MemoryUsage) -> None:
        units = list(self.units(event, history_text(event)))
        vectors = self.embed([key for key, _, _ in units], usage)
        label = f"{event.task} {event.kind}"
        if event.feedback is not None:
            label += f" feedback={event.feedback:g}"
        for (_, text, chunk), vector in zip(units, vectors, strict=True):
            self.entries.append(
                dict(
                    position=event.position,
                    chunk=chunk,
                    vector=vector,
                    content=f"[{label}]\n{text}",
                )
            )
        usage.actual_writes = len(units)

    def search(self, query: MemoryQuery, *, usage: MemoryUsage) -> list[MemoryItem]:
        if not self.entries:
            return []
        (vector,) = self.embed([query.text], usage)
        ranked = [
            (sum(map(mul, vector, e["vector"])), e)
            for e in self.entries
            if e["position"] < query.position
        ]
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        items = []
        prefix = ""
        for score, entry in ranked[:TOP_K]:
            text = entry["content"]
            candidate = prefix + text
            encoded = self.encoder.encode(candidate, add_special_tokens=False)
            truncated = len(encoded.ids) > self.budget
            if truncated:
                # Include separators in the budget and cut on a Unicode boundary.
                end = encoded.offsets[self.budget][0]
                while (
                    end > len(prefix)
                    and len(self.encoder.encode(candidate[:end], add_special_tokens=False).ids)
                    > self.budget
                ):
                    end -= 1
                text = candidate[len(prefix) : end]
                if not text.partition("\n")[2].strip():
                    break
            items.append(MemoryItem(text, (entry["position"],), score, entry["chunk"], truncated))
            if truncated:
                break
            prefix = candidate + "\n\n"
        return items
