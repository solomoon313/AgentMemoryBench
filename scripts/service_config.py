import os
import tomllib
from urllib.parse import urlsplit


def load_services(path):
    with path.open("rb") as f:
        config = tomllib.load(f)
    for role in ("memory", "judge", "embedding", "reranker"):
        spec = config[role]
        spec["base_url"] = os.getenv(f"AMB_{role.upper()}_URL", spec["base_url"]).rstrip("/")
        url = urlsplit(spec["base_url"])
        if (
            url.scheme not in ("http", "https")
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError(f"Invalid service URL for {role}")
        if role in ("memory", "judge"):
            if spec["provider"] not in ("vllm", "siliconflow") or spec["timeout"] <= 0:
                raise ValueError(f"Check {role} provider and timeout")
        if "api_key" in spec:
            raise ValueError("Use environment variables for API keys")
    return config
