"""B2 indexes raw passages with BGE-M3 and uses no memory LLM."""

from ..base import MemoryEvent
from ..retrieval import RetrievalMemory

CHUNK_TOKENS = 512


class ChunkRAG(RetrievalMemory):
    top_k = 8

    def units(self, event: MemoryEvent, text: str):
        # Slice original text to preserve whitespace and multibyte characters.
        offsets = self.encoder.encode(text, add_special_tokens=False).offsets
        start = 0
        for number, i in enumerate(range(0, len(offsets), CHUNK_TOKENS)):
            end = offsets[i + CHUNK_TOKENS][0] if i + CHUNK_TOKENS < len(offsets) else len(text)
            chunk = text[start:end]
            if chunk.strip():
                yield chunk, chunk, number
            start = end
