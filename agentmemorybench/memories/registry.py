"""Configuration and state of the fixed-access memory methods."""

import os
from contextlib import AbstractContextManager, closing
from dataclasses import KW_ONLY, dataclass, field
from hashlib import sha256
from typing import Callable, Literal

from .. import siliconflow
from ..services import MEMORY
from . import retrieval, runtime
from .ace import memory as ace
from .awm import memory as awm
from .base import SearchMemory, SkillMemory
from .chunk_rag.memory import CHUNK_TOKENS, ChunkRAG
from .everos import memory as everos
from .mem0 import memory as mem0
from .recent_context import open_recent
from .reme import memory as reme
from .streamicl.memory import StreamICL
from .xskill import memory as xskill


@dataclass(frozen=True)
class Method:
    access: Literal["none", "retrieval", "skill", "playbook", "recent"]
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

    @property
    def uses_budget(self):
        return self.access in {"retrieval", "playbook", "recent"}


METHODS = {
    "none": Method("none", runtime.open_none),
    "recent-context": Method(
        "recent",
        open_recent,
        options=dict(
            protocol="recent-context-v1",
            chunk_tokens=CHUNK_TOKENS,
            write_policy="all",
            truncation_policy="chronological_suffix",
        ),
    ),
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
            profile_model=everos.PROFILE_MODEL,
            profile_base_url=siliconflow.LOCAL_URL,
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
            buffer="stream",
        ),
    ),
    "xskill": Method(
        "skill",
        lambda ctx: closing(xskill.XSkill(ctx)),
        role="XSkill",
        venv=".venv-xskill",
        options=dict(
            protocol=xskill.PROTOCOL,
            revision=xskill.REVISION,
            description_language="en",
            model_source="agent",
            base_url=siliconflow.LOCAL_URL,
            agno="3.3.4",
            skill_opt=False,
            canary=False,
            threshold=10,
            tool_call_limit=xskill.LIMITS,
            llm_call_limit=xskill.LIMITS,
            max_context=MEMORY.get("max_context", 32768),
            write_policy="all",
        ),
    ),
    "ace": Method(
        "playbook",
        lambda ctx: closing(ace.ACE(ctx)),
        role="ACE",
        venv=".venv-ace",
        options=dict(
            protocol=ace.PROTOCOL,
            revision=ace.REVISION,
            model=ace.MODEL,
            temperature=0,
            enable_thinking=False,
            max_tokens=4096,
            ground_truth=False,
            update_every=1,
            write_policy="all",
            bulletpoint_analyzer=False,
        ),
    ),
    "reme": Method(
        "retrieval",
        lambda ctx: ctx.workspace(reme.ReMe, model=MEMORY.get("model", ctx.plan["model"])),
        top_k=reme.TOP_K,
        role="ReMe",
        venv=".venv-reme",
        local_only=True,
        options=dict(
            protocol=reme.PROTOCOL,
            model_source="agent",
            base_url=siliconflow.LOCAL_URL,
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
    if MEMORY and method.role:
        options = settings[memory]
        for field in ("base_url", "profile_base_url", "model_source"):
            options.pop(field, None)
        for field in ("extractor", "profile_model"):
            if field in options:
                options[field] = MEMORY["model"]
        options.update(model=MEMORY["model"], provider=MEMORY["provider"], enable_thinking=False)
    if not method.uses_budget:
        return settings
    if not tokenizer or memory_tokens < 1:
        raise ValueError("Retrieval requires --tokenizer and positive --memory-tokens")
    if method.access in {"playbook", "recent"}:
        settings[memory].update(
            memory_tokens=memory_tokens, tokenizer_sha256=sha256(tokenizer.read_bytes()).hexdigest()
        )
        return settings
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
