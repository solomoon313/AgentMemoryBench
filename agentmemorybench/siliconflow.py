"""SiliconFlow credentials and account failures shared by scoring and memory."""

import os
from getpass import getpass

from .services import JUDGE, MEMORY

BASE_URL = "https://api.siliconflow.cn/v1"
MEM0_KEY = "MEM0_SILICONFLOW_API_KEY"
AWM_KEY = "AWM_SILICONFLOW_API_KEY"
LOCAL_ROLES = {"ReMe", "XSkill"}
LOCAL_URL = "http://127.0.0.1:18080/v1"
DEFAULT_AGENT_MODEL = "Qwen/Qwen3.8-27B"
REME_KEY = "REME_VLLM_API_KEY"
EVEROS_KEY = "EVEROS_SILICONFLOW_API_KEY"


class AccountPaused(RuntimeError):
    """Retrying with the same account cannot fix a key or balance error."""


def service(role):
    if role == "Embedding":
        return {}
    return JUDGE if role == "Judge" else MEMORY


def local(role):
    spec = service(role)
    return spec["provider"] == "vllm" if spec else role in LOCAL_ROLES


def key_name(role: str) -> str:
    if service(role):
        return "AMB_JUDGE_API_KEY" if role == "Judge" else "AMB_MEMORY_API_KEY"
    if role in {"Judge", "Embedding"}:
        return "SILICONFLOW_API_KEY"
    if local(role):
        return f"{role.upper()}_VLLM_API_KEY"
    return f"{role.upper()}_SILICONFLOW_API_KEY"


def api_key(role: str) -> str:
    env = key_name(role)
    if service(role) and local(role):
        return os.getenv(env, "").strip() or "local"
    if local(role):
        key = os.getenv(env) or getpass(f"{role} local vLLM API key (hidden, Enter for local): ")
        return key.strip() or "local"
    key = os.getenv(env) or getpass(f"{role} SiliconFlow API key (hidden): ")
    if not key.strip():
        raise SystemExit(f"{env} is required.")
    return key.strip()


def check_account_error(cause, role):
    status = getattr(cause, "status_code", None)
    if local(role):
        if status in (401, 403):
            raise AccountPaused(f"{role}: local vLLM rejected the API key") from cause
        return
    if status == 401:
        raise AccountPaused(f"{role}: SiliconFlow rejected the API key") from cause
    if status in (400, 402, 403):
        message = str(cause).lower()
        if (
            status == 402
            or str(getattr(cause, "code", "")) == "30001"
            or any(
                s in message
                for s in ("insufficient balance", "balance is insufficient", "余额不足")
            )
        ):
            raise AccountPaused(f"{role}: Insufficient SiliconFlow balance") from cause
        if any(
            s in message
            for s in (
                "invalid api key",
                "api key expired",
                "invalid token",
                "密钥无效",
                "密钥已过期",
            )
        ):
            raise AccountPaused(f"{role}: SiliconFlow rejected the API key") from cause


def redact(message: str) -> str:
    for name, key in os.environ.items():
        if key and (
            name.endswith("_API_KEY")
        ):
            message = message.replace(key, "[redacted]")
    return message
