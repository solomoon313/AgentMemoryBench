"""Read committed events and recover the first unfinished execution in a verified run."""

import json
from hashlib import sha256
from pathlib import Path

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


def terminal_trace(run: Path, event: dict, model: str):
    task = event["task"]
    found = None
    for candidate in (run / "traces").glob(f"{task}-{event['index']}-*.json"):
        previous = json.loads(candidate.read_text(encoding="utf-8"))
        if "error" in previous or not previous.get("turns"):
            continue
        last = previous["turns"][-1].get("response", {})
        if not last.get("finish"):
            continue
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
