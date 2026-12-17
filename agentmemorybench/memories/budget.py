"""Apply the common injection budget after method-specific retrieval."""

from .base import MemoryItem

DEFAULT_BUDGET = 16384


def pack_memory(items: list[MemoryItem], encoder, budget: int, record: dict) -> str:
    """Keep the longest ranked prefix of whole items. Only item one may be split."""
    texts = [item.content for item in items]
    payload = "\n\n".join(texts)
    count = len(items)
    raw = used = None if payload else 0
    partial = False
    if payload and encoder:
        encoded = encoder.encode(payload, add_special_tokens=False)
        raw = used = len(encoded.ids)
        while used > budget and count > 1:
            count -= 1
            payload = "\n\n".join(texts[:count])
            encoded = encoder.encode(payload, add_special_tokens=False)
            used = len(encoded.ids)
        if used > budget:
            partial = True
            end = encoded.offsets[budget][0]
            while len(encoder.encode(payload[:end], add_special_tokens=False).ids) > budget:
                end -= 1
            payload = payload[:end]
            used = len(encoder.encode(payload, add_special_tokens=False).ids)
            count = int(bool(payload))
    record.update(
        retrieved_items=len(items),
        retrieved_tokens=raw,
        injected_items=count,
        injected_tokens=used,
        injected_chars=len(payload),
        truncated_tokens=raw - used if raw is not None else None,
        truncated=partial or count < len(items),
        read_positions=[p for item in items[:count] for p in item.source_positions],
    )
    if items:
        record["retrieval"] = [
            dict(
                positions=item.source_positions,
                score=item.score,
                chunk=item.chunk,
                injected=i < count,
                truncated=partial and i == 0,
            )
            for i, item in enumerate(items)
        ]
    return payload
