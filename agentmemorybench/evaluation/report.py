"""Summarize completed streams without re-reading trajectories."""

import csv
import json
from pathlib import Path

from ..memories.ace.memory import RECOVERY_FIELDS
from ..memories.awm.memory import METRICS as AWM_FIELDS
from ..memories.everos.memory import ATOMIC_FIELDS
from ..memories.reme.memory import PHASE_FIELDS
from ..memories.xskill.memory import METRICS as XSKILL_FIELDS
from .efficiency import memory_metrics, reported_coverage


def report(root: Path, streams: list[str]):
    metrics = (
        "agent_tokens memory_llm_tokens embedding_tokens rerank_tokens "
        "retrieved_items retrieved_tokens injected_items injected_tokens truncated_tokens "
        "search_calls update_calls search_elapsed_s update_elapsed_s snapshot_elapsed_s "
        "update_excl_snapshot_s memory_llm_calls embedding_calls rerank_calls judge_calls"
    ).split()
    if any(slug.startswith("ace/") for slug in streams):
        metrics.extend(RECOVERY_FIELDS)
    if any(slug.startswith("awm/") for slug in streams):
        metrics.extend(AWM_FIELDS)
    if any(slug.startswith("everos/") for slug in streams):
        metrics.extend(ATOMIC_FIELDS)
    if any(slug.startswith("reme/") for slug in streams):
        metrics.extend(PHASE_FIELDS)
    if any(slug.startswith("xskill/") for slug in streams):
        metrics.extend(XSKILL_FIELDS)
    fields = [
        "stream",
        "status",
        "qa",
        "qa_correct",
        "qa_accuracy",
        "execution",
        "successes",
        "success_rate",
        *metrics,
        "known_agent_tokens",
        "agent_tokens_covered",
        "agent_token_coverage",
        "truncation_rate",
        "writes",
        "actions",
        "wall_elapsed_s",
    ]
    rows = []
    for slug in streams:
        path = root / "runs" / slug / "cost.json"
        if not path.exists():
            rows.append(dict(stream=slug, status="incomplete"))
            continue
        cost = json.loads(path.read_text(encoding="utf-8"))
        qa = cost["by_kind"].get("qa", {}).get("count", 0)
        execution = cost["by_kind"].get("execution", {}).get("count", 0)
        total = memory_metrics(cost["total"])
        rows.append(
            dict(
                stream=slug,
                status="complete",
                qa=qa,
                qa_correct=cost["qa_correct"],
                qa_accuracy=cost["qa_correct"] / qa if qa else None,
                execution=execution,
                successes=cost["execution_successes"],
                success_rate=cost["execution_successes"] / execution if execution else None,
                **{k: total.get(k) for k in metrics},
                **reported_coverage(cost, qa + execution),
                truncation_rate=cost.get("truncation_rate", 0),
                writes=total["actual_writes"],
                actions=total["action_count"],
                wall_elapsed_s=cost["wall_elapsed_s"],
            )
        )
    path = root / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{sum(r['status'] == 'complete' for r in rows)}/{len(rows)} complete | {path}")
