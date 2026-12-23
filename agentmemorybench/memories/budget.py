"""Apply the common injection budget after method-specific retrieval."""

from .base import MemoryItem

DEFAULT_BUDGET = 16384


def pack_memory(
    items: list[MemoryItem], encoder, budget: int, record: dict, *, recent=False
) -> str:
    """Pack ranked whole items, or keep the newest suffix for RecentContext."""
    texts = [item.content for item in items]
    payload = "\n\n".join(texts)
    count = len(items)
    first = 0
    raw = used = None if payload else 0
    partial = False
    if payload and encoder:
        encoded = encoder.encode(payload, add_special_tokens=False)
        raw = used = len(encoded.ids)
        if recent and raw > budget:
            # Slice the original string, never decode a partial Unicode token.
            start = encoded.offsets[-budget][0]
            used = len(encoder.encode(payload[start:], add_special_tokens=False).ids)
            while used > budget:
                start += 1
                used = len(encoder.encode(payload[start:], add_special_tokens=False).ids)
            payload = payload[start:]
            record["recent_offset_chars"] = start
            for text in texts:
                if start < len(text):
                    partial = start > 0
                    break
                start -= len(text) + 2
                first += 1
            count -= first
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
        read_positions=[p for item in items[first : first + count] for p in item.source_positions],
    )
    if items:
        record["retrieval"] = [
            dict(
                positions=item.source_positions,
                score=item.score,
                chunk=item.chunk,
                injected=first <= i < first + count,
                truncated=partial and i == first,
            )
            for i, item in enumerate(items)
        ]
    return payload
