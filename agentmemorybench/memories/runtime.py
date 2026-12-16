"""Configuration and state of the fixed-access memory methods."""

import os
import json
from contextlib import closing, nullcontext
from hashlib import sha256

from .. import siliconflow
from . import retrieval
from .mem0 import memory as mem0
from .chunk_rag.memory import CHUNK_TOKENS, ChunkRAG
from .no_memory.memory import NoMemory
from .streamicl.memory import StreamICL

RETRIEVERS = {"streamicl": StreamICL, "chunk-rag": ChunkRAG}
MEMORIES = ("none", *RETRIEVERS, "mem0")


def settings_for(memory, tokenizer, memory_tokens, embedding_backend):
    if memory not in MEMORIES:
        raise ValueError(f"Unknown memory method {memory!r}. Available: {MEMORIES}")
    if memory == "none":
        return {}
    if not tokenizer or memory_tokens < 1:
        raise ValueError("Retrieval requires --tokenizer and positive --memory-tokens")
    settings = {}
    if memory == "mem0":
        if embedding_backend != "local":
            raise ValueError("Mem0 requires local BGE-M3")
        settings["mem0"] = dict(
            version="2.2.1",
            session_format=mem0.SESSION_FORMAT,
            extractor=mem0.MODEL,
            temperature=0,
            enable_thinking=False,
            reranker=mem0.RERANK_MODEL,
            pair_tokens=1024,
            threshold=0.0,
            bge_tokenizer=os.getenv("AMB_BGE_TOKENIZER"),
        )
    settings["retrieval"] = dict(
        embedding_model=retrieval.MODEL,
        embedding_backend=embedding_backend,
        top_k=mem0.TOP_K if memory == "mem0" else RETRIEVERS[memory].top_k,
        write_policy="sessions_and_full_success" if memory == "streamicl" else "all",
        truncation_policy="ranked_whole_items",
        memory_tokens=memory_tokens,
        chunk_tokens=CHUNK_TOKENS if memory == "chunk-rag" else None,
        tokenizer_sha256=sha256(tokenizer.read_bytes()).hexdigest(),
    )
    return settings


def open_memory(name, run, completed, encoder, backend, slots, plan, data):
    if name == "none":
        return nullcontext(NoMemory())
    if name == "mem0":
        with (data / "conversations.jsonl").open(encoding="utf8") as file:
            conversation = next(
                row for row in map(json.loads, file) if row["conversation_idx"] == plan["history"]
            )
        sessions = mem0.session_inputs(conversation)
        for event in plan["events"]:
            if event["kind"] == "session" and event["text"] not in sessions:
                raise ValueError(f"LoCoMo session {event['session']} differs from the frozen plan")
        return closing(mem0.Mem0(run, len(completed), slots, sessions=sessions))
    if backend == "siliconflow":
        os.environ["SILICONFLOW_API_KEY"] = siliconflow.api_key("Embedding")
    bank = RETRIEVERS[name](encoder, backend)
    for item in completed:
        bank.entries.extend(item.pop("entries"))
    return nullcontext(bank)
