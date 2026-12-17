"""Freeze the agent and local worker configuration separately from sampling plans."""

import hashlib
import inspect
import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from .agents.claude_code import build_prompts
from .memories.registry import METHODS


def probe(program, *args):
    executable = shutil.which(program)
    if not executable:
        return None
    try:
        return (
            subprocess.check_output(
                [executable, *args], text=True, stderr=subprocess.DEVNULL, timeout=5
            ).strip()
            or None
        )
    except (OSError, subprocess.SubprocessError):
        return None


def freeze_protocol(root: Path, args, plans_from: Path | None = None):
    """Measure only this launch. Do not infer previous launches from today's machine."""
    path = root / "protocol.json"
    images = None
    if urlparse(args.url).hostname in {"127.0.0.1", "localhost"}:
        names = probe(
            "docker",
            "ps",
            "--filter",
            "label=com.docker.compose.project=agentmemorybench",
            "--format",
            "{{.Names}}",
        )
        if names:
            rows = probe(
                "docker",
                "inspect",
                "--type",
                "container",
                "--format",
                "{{.Name}} {{.Config.Image}} {{.Image}}",
                *names.splitlines(),
            )
            if rows:
                images = {
                    name.lstrip("/"): dict(tag=tag, id=image)
                    for name, tag, image in (row.split() for row in rows.splitlines())
                }
    current = dict(
        claude_version=probe("claude", "--version"),
        qa_max_turns=None,
        execution_budget="worker",
        builtin_tools={m: ["Skill"] if METHODS[m].access == "skill" else [] for m in args.memory},
        prompt_builder_sha256=hashlib.sha256(inspect.getsource(build_prompts).encode()).hexdigest(),
        docker_images=images,
    )
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf8"))
        changed = [k for k, v in current.items() if saved[k] != v]
        if changed:
            raise ValueError(
                f"Protocol mismatch in {path}: {', '.join(changed)}. Restore the original runtime or choose a new --output."
            )
        return
    if plans_from is not None:
        reference = plans_from / "protocol.json"
        if not (plans_from / "batch.json").is_file():
            raise ValueError(f"Source batch unavailable at {plans_from}")
        source = json.loads(reference.read_bytes()) if reference.is_file() else {}
        # Built-in tools belong to each method. A null turn limit means unlimited.
        unverified = []
        for key, value in current.items():
            if key == "builtin_tools":
                continue
            if key not in source or (key != "qa_max_turns" and source[key] is None):
                unverified.append(key)
            elif source[key] != value:
                raise ValueError(f"Source protocol mismatch in {reference}: {key}")
        if source.get("previous_runs_unverified"):
            unverified.append("previous_runs")
        if unverified:
            print(
                f"Source protocol unverified at {plans_from}: {', '.join(unverified)}", flush=True
            )
        current["source_unverified"] = unverified
    current["previous_runs_unverified"] = (root / "runs").exists()
    path.write_text(json.dumps(current, indent=2, sort_keys=True), encoding="utf8")
