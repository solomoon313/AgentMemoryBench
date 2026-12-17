"""Read committed events and recover the first unfinished execution in a verified run."""

import json
from hashlib import sha256
from pathlib import Path

from .evaluation.efficiency import memory_metrics
from .tracing.episode import original_request as original_request
from .tracing.episode import terminal_trace as terminal_trace
from .tracing.episode import worker_turns as worker_turns


def load_completed(run: Path, spec: dict, questions: Path, resumable: bool):
    """Return None for a finished run. Events must form a contiguous prefix."""
    saved = run / "manifest.json"
    checkpoints = run / "checkpoints"
    completed = []
    if resumable:
        if spec["judge"]:
            spec["references_sha256"] = sha256(questions.read_bytes()).hexdigest()
        if saved.exists():
            previous = json.loads(saved.read_text(encoding="utf-8"))
            # Compare the frozen content hash, keeping the original path on disk.
            settings = spec.get("retrieval") or spec.get(spec.get("memory"), {})
            if settings.get("tokenizer_sha256"):
                previous["tokenizer"] = spec["tokenizer"]
            if previous != spec:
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
