"""Configuration and state of the fixed-access memory methods."""

import os
import json
from contextlib import closing, nullcontext
from hashlib import sha256

from .. import siliconflow
from . import retrieval
from .everos import memory as everos
from .mem0 import memory as mem0
from .chunk_rag.memory import CHUNK_TOKENS, ChunkRAG
from .no_memory.memory import NoMemory
from .streamicl.memory import StreamICL

RETRIEVERS = {"streamicl": StreamICL, "chunk-rag": ChunkRAG}
MEMORIES = ("none", *RETRIEVERS, "mem0", "everos")


def settings_for(memory, tokenizer, memory_tokens, embedding_backend):
    if memory not in MEMORIES:
        raise ValueError(f"Unknown memory method {memory!r}. Available: {MEMORIES}")
    if memory == "none":
        return {}
    if not tokenizer or memory_tokens < 1:
        raise ValueError("Retrieval requires --tokenizer and positive --memory-tokens")
    settings = {}
    if memory == "everos":
        if embedding_backend != "local":
            raise ValueError("EverOS requires local BGE-M3")
        top_k = everos.TOP_K
        settings["everos"] = dict(
            protocol=everos.PROTOCOL,
            version="1.8.0",
            mode="chat",
            extractor="Qwen/Qwen3-14B",
            temperature=0,
            enable_thinking=False,
            embedding_dims=1024,
            method="hybrid",
            include_profile=True,
            top_k_per_owner=top_k,
            reranker=retrieval.RERANK_MODEL,
            pair_tokens=1024,
        )
    elif memory == "mem0":
        top_k = mem0.TOP_K
        if embedding_backend != "local":
            raise ValueError("Mem0 requires local BGE-M3")
        settings["mem0"] = dict(
            version="2.2.1",
            session_format=mem0.SESSION_FORMAT,
            extractor=mem0.MODEL,
            temperature=0,
            enable_thinking=False,
            reranker=retrieval.RERANK_MODEL,
            pair_tokens=1024,
            threshold=0.0,
            bge_tokenizer=os.getenv("AMB_BGE_TOKENIZER"),
        )
    else:
        top_k = RETRIEVERS[memory].top_k
    settings["retrieval"] = dict(
        embedding_model=retrieval.MODEL,
        embedding_backend=embedding_backend,
        top_k=top_k,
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
    if name in {"mem0", "everos"}:
        with (data / "conversations.jsonl").open(encoding="utf8") as file:
            conversation = next(
                row for row in map(json.loads, file) if row["conversation_idx"] == plan["history"]
            )
        if name == "everos":
            return closing(everos.EverOS(run, len(completed), slots, conversation, plan["events"]))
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
