"""Read current and legacy episode traces without mixing model and worker turns."""

import json
from pathlib import Path

from ..environments.session import GRADED_STATUSES, tool_observations


def original_request(trace):
    """Exclude injected history and KG examples from subsequent memory updates."""
    if "worker" in trace:
        return dict(role="user", content=trace["worker"]["request"])
    initial = trace["initial"]
    message = initial["messages"][-1]
    return {**message, "content": message["content"][initial.get("request_start", 0) :]}


def worker_turns(trace):
    if "worker" in trace:
        return trace["worker"]["turns"]
    return [turn for turn in trace["turns"] if turn.get("source") != "skill"]


def execution_messages(trace):
    """Use the original task and only observations exposed to the agent."""
    messages = [original_request(trace)]
    missing = []
    for step, turn in enumerate(worker_turns(trace), 1):
        if "response" not in turn:
            missing.append(step)
            continue
        messages.append(turn["action"])
        if turn["action"].get("tool_calls"):
            messages.extend(tool_observations(turn))
    return messages, missing


def terminal_trace(run: Path, event: dict, model: str):
    task = event["task"]
    found = None
    for candidate in (run / "traces").glob(f"{task}-{event['index']}-*.json"):
        previous = json.loads(candidate.read_text(encoding="utf-8"))
        # Older start_sample failures were saved before a session supplied turns.
        if "error" in previous and not {
            "session_id",
            "turns",
            "worker",
            "status",
            "reward",
        }.intersection(previous):
            continue
        turns = worker_turns(previous)
        last = turns[-1].get("response", {}) if turns else {}
        if previous.get("status") == "agent stopped early":
            # A successful CLI text exit is a scored failure, even with zero actions.
            cli = previous.get("cli") or {}
            if (
                "error" in previous
                or cli.get("exit_code") != 0
                or cli.get("is_error") is not False
                or any(t.get("response", {}).get("finish") is not False for t in turns)
            ):
                raise ValueError(f"Inconsistent early exit: {candidate}")
            last = dict(status="agent stopped early", reward=0)
        elif not last.get("finish") or last["status"] not in GRADED_STATUSES:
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
