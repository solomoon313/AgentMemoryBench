"""Configuration and state of the fixed-access memory methods."""

import os
from contextlib import AbstractContextManager
from dataclasses import KW_ONLY, dataclass, field
from hashlib import sha256
from typing import Callable, Literal

from . import retrieval, runtime
from .awm import memory as awm
from .base import SearchMemory, SkillMemory
from .chunk_rag.memory import CHUNK_TOKENS, ChunkRAG
from .everos import memory as everos
from .mem0 import memory as mem0
from .reme import memory as reme
from .streamicl.memory import StreamICL


@dataclass(frozen=True)
class Method:
    access: Literal["none", "retrieval", "skill"]
    open: Callable[[runtime.StreamContext], AbstractContextManager[SearchMemory | SkillMemory]]
    _: KW_ONLY
    top_k: int | None = None
    role: str | None = None
    venv: str = ".venv"
    local_only: bool = False
    write_policy: str = "all"
    chunk_tokens: int | None = None
    options: dict = field(default_factory=dict)
    resume_env: tuple[str, ...] = ()


METHODS = {
    "none": Method("none", runtime.open_none),
    "streamicl": Method(
        "retrieval",
        lambda ctx: ctx.index(StreamICL),
        top_k=StreamICL.top_k,
        write_policy="sessions_and_full_success",
    ),
    "chunk-rag": Method(
        "retrieval",
        lambda ctx: ctx.index(ChunkRAG),
        top_k=ChunkRAG.top_k,
        chunk_tokens=CHUNK_TOKENS,
    ),
    "mem0": Method(
        "retrieval",
        runtime.open_mem0,
        top_k=mem0.TOP_K,
        role="Mem0",
        venv=".venv-mem0",
        local_only=True,
        resume_env=("export AMB_BGE_TOKENIZER=/opt/llm-serving/models/bge-m3/tokenizer.json",),
        options=dict(
            version="2.2.1",
            session_format=mem0.SESSION_FORMAT,
            extractor=mem0.MODEL,
            temperature=0,
            enable_thinking=False,
            reranker=retrieval.RERANK_MODEL,
            pair_tokens=1024,
            threshold=0.0,
        ),
    ),
    "everos": Method(
        "retrieval",
        lambda ctx: ctx.workspace(everos.EverOS),
        top_k=everos.TOP_K,
        role="EverOS",
        venv=".venv-everos",
        local_only=True,
        options=dict(
            protocol=everos.PROTOCOL,
            version="1.8.0",
            mode="chat",
            extractor="Qwen/Qwen3-14B",
            temperature=0,
            enable_thinking=False,
            embedding_dims=1024,
            method="hybrid",
            include_profile=True,
            top_k_per_owner=everos.TOP_K,
            reranker=retrieval.RERANK_MODEL,
            pair_tokens=1024,
        ),
    ),
    "awm": Method(
        "retrieval",
        lambda ctx: ctx.index(awm.AWM, ctx.run, ctx.slots),
        top_k=awm.AWM.top_k,
        role="AWM",
        write_policy="sessions_and_full_success",
        options=dict(
            protocol=awm.PROTOCOL,
            batch_size=awm.BATCH_SIZE,
            embedding_key="name_description",
            model=awm.MODEL,
            temperature=0,
            enable_thinking=False,
            prompt_sha256=sha256(awm.PROMPT.encode()).hexdigest(),
            locomo_prompt_sha256=sha256(awm.LOCOMO_PROMPT.encode()).hexdigest(),
        ),
    ),
    "reme": Method(
        "retrieval",
        lambda ctx: ctx.workspace(reme.ReMe),
        top_k=reme.TOP_K,
        role="ReMe",
        venv=".venv-reme",
        local_only=True,
        options=dict(
            protocol=reme.PROTOCOL,
            extractor=reme.MODEL,
            temperature=0,
            enable_thinking=False,
            embedding_dims=1024,
            method="hybrid",
            dream="session_end",
        ),
    ),
}
MEMORIES = tuple(METHODS)


def settings_for(memory, tokenizer, memory_tokens, embedding_backend):
    if memory not in METHODS:
        raise ValueError(f"Unknown memory method {memory!r}. Available: {MEMORIES}")
    method = METHODS[memory]
    settings = {memory: method.options.copy()} if method.options else {}
    if method.access != "retrieval":
        return settings
    if not tokenizer or memory_tokens < 1:
        raise ValueError("Retrieval requires --tokenizer and positive --memory-tokens")
    if method.local_only and embedding_backend != "local":
        raise ValueError(f"{method.role} requires local BGE-M3")
    if memory == "mem0":
        settings[memory]["bge_tokenizer"] = os.getenv("AMB_BGE_TOKENIZER")
    settings["retrieval"] = dict(
        embedding_model=retrieval.MODEL,
        embedding_backend=embedding_backend,
        top_k=method.top_k,
        write_policy=method.write_policy,
        truncation_policy="ranked_whole_items",
        memory_tokens=memory_tokens,
        chunk_tokens=method.chunk_tokens,
        tokenizer_sha256=sha256(tokenizer.read_bytes()).hexdigest(),
    )
    return settings
