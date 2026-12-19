"""Resolved service settings inherited by spawn workers. Secrets stay in the environment."""

import json
import os

# Absent for historical CLI runs. Keep their model selection and checkpoint format.
CONFIG = json.loads(os.environ.get("AMB_SERVICES_JSON", "{}"))
MEMORY = CONFIG.get("memory", {})
JUDGE = CONFIG.get("judge", {})
EMBEDDING = CONFIG.get("embedding", {})
RERANKER = CONFIG.get("reranker", {})


def thinking_off(provider):
    if provider == "vllm":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {"enable_thinking": False}


def protocol(use_memory):
    roles = ["judge"]
    if use_memory:
        roles.append("memory")
    return {
        role: dict(model=CONFIG[role]["model"], provider=CONFIG[role]["provider"], thinking=False)
        for role in roles
    }
