"""Shared online dense retrieval. Only agent-visible history enters this index."""

import math
import os
from functools import cached_property
from operator import mul

from ..services import EMBEDDING, RERANKER
from .base import MemoryEvent, MemoryItem, MemoryQuery, MemoryUsage

ENDPOINTS = {
    "local": EMBEDDING.get("base_url", "http://127.0.0.1:18081/v1"),
    "siliconflow": "https://api.siliconflow.cn/v1",
}
MODEL = EMBEDDING.get("model", "BAAI/bge-m3")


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


def history_label(event: MemoryEvent) -> str:
    label = f"{event.task} {event.kind}"
    if event.feedback is not None:
        label += f" feedback={event.feedback:g}"
    return f"[{label}]\n"


class RetrievalMemory:
    """One cosine index per stream shared by all domains."""

    top_k: int

    def __init__(self, encoder, backend: str = "local"):
        self.encoder = encoder
        self.backend = backend
        self.entries = []

    def close(self):
        if "api" in self.__dict__:
            self.api.close()

    def units(self, event: MemoryEvent, text: str):
        """Yield (embedding key, payload, optional chunk number)."""
        raise NotImplementedError

    @cached_property
    def api(self):
        from openai import OpenAI

        key = "local" if self.backend == "local" else os.environ["SILICONFLOW_API_KEY"]
        return OpenAI(base_url=ENDPOINTS[self.backend], api_key=key, timeout=60, max_retries=0)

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
        label = history_label(event)
        for (_, text, chunk), vector in zip(units, vectors, strict=True):
            self.entries.append(
                dict(
                    position=event.position,
                    chunk=chunk,
                    vector=vector,
                    content=label + text,
                )
            )
        usage.actual_writes = len(units)

    def checkpoint(self, event: MemoryEvent, usage: MemoryUsage) -> dict:
        return {"entries": self.entries[-usage.actual_writes :] if usage.actual_writes else []}

    def restore(self, item: dict) -> None:
        self.entries.extend(item.pop("entries"))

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
        return [
            MemoryItem(e["content"], tuple(e.get("positions", (e["position"],))), score, e["chunk"])
            for score, e in ranked[: self.top_k]
        ]


RERANK_URL = RERANKER.get("base_url", "http://127.0.0.1:18082/v1") + "/rerank"
RERANK_MODEL = RERANKER.get("model", "BAAI/bge-reranker-v2-m3")


def rerank(client, query, documents, usage):
    response = client.post(
        RERANK_URL,
        json={
            "model": RERANK_MODEL,
            "query": query,
            "documents": documents,
        },
    )
    response.raise_for_status()
    body = response.json()
    rows = body["results"]
    if sorted(r["index"] for r in rows) != list(range(len(documents))):
        raise RuntimeError("Reranker did not return every candidate exactly once")
    usage.rerank_calls += 1
    usage.rerank_tokens += body["usage"]["total_tokens"]
    return [(row["index"], row["relevance_score"]) for row in rows]
