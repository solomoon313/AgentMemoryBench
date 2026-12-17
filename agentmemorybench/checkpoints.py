"""Read committed events and recover the first unfinished execution in a verified run."""

import json
from hashlib import sha256
from pathlib import Path

from .environments.session import GRADED_STATUSES
from .evaluation.efficiency import memory_metrics


def load_completed(run: Path, spec: dict, questions: Path, resumable: bool):
    """Return None for a finished run. Events must form a contiguous prefix."""
    saved = run / "manifest.json"
    checkpoints = run / "checkpoints"
    completed = []
    if resumable:
        if spec["judge"]:
            spec["references_sha256"] = sha256(questions.read_bytes()).hexdigest()
        if saved.exists():
            if json.loads(saved.read_text(encoding="utf-8")) != spec:
                raise ValueError(f"Different plan or run settings in {run}")
            if (run / "cost.json").exists():
                print(f"Already complete: {run}", flush=True)
                return None
        checkpoints.mkdir(exist_ok=True)
        for i, path in enumerate(sorted(checkpoints.glob("*.done.json"))):
            item = json.loads(path.read_text(encoding="utf-8"))
            if item["record"]["position"] != i:
                raise ValueError(f"Missing checkpoint at position {i} in {run}")
            item["record"]["cost"] = memory_metrics(item["record"]["cost"])
            completed.append(item)
    if not saved.exists():
        saved.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    return completed


def original_request(trace):
    """Exclude injected history and KG examples from subsequent memory updates."""
    if "worker" in trace:
        return dict(role="user",content=trace["worker"]["request"])
    initial = trace["initial"]
    message = initial["messages"][-1]
    return {**message, "content": message["content"][initial.get("request_start", 0) :]}


def worker_turns(trace):
    if "worker" in trace:
        return trace["worker"]["turns"]
    return [turn for turn in trace["turns"] if turn.get("source") != "skill"]


def terminal_trace(run: Path, event: dict, model: str):
    task = event["task"]
    found = None
    for candidate in (run / "traces").glob(f"{task}-{event['index']}-*.json"):
        previous = json.loads(candidate.read_text(encoding="utf-8"))
        turns = worker_turns(previous)
        if not turns:
            continue
        last = turns[-1].get("response", {})
        if not last.get("finish") or last["status"] not in GRADED_STATUSES:
            continue
        if "error" in previous:
            # Older CLI parsers could fail after the Worker had already graded the
            # episode. Recover only the missing summary, keeping the raw trace intact.
            if "cli" in previous or not previous["error"].startswith(
                "Unterminated string starting at:"
            ):
                continue
            previous.setdefault("status", last["status"])
            previous.setdefault("reward", last["reward"])
            previous["cli"] = dict(is_error=True, subtype="JSONDecodeError")
        if (
            found is not None
            or previous["task"] != task
            or previous["index"] != event["index"]
            or previous["model"] != model
            or previous["status"] != last["status"]
            or previous["reward"] != last["reward"]
        ):
            raise ValueError(f"Ambiguous or inconsistent terminal trace: {candidate}")
        found = candidate, previous
    return found
