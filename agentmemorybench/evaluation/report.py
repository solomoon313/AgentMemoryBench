"""Summarize completed streams without re-reading trajectories."""

import csv
import json
from pathlib import Path

from .efficiency import memory_metrics


def report(root: Path, streams: list[str]):
    metrics = (
        "agent_tokens memory_llm_tokens embedding_tokens rerank_tokens "
        "retrieved_items retrieved_tokens injected_items injected_tokens truncated_tokens "
        "search_calls update_calls search_elapsed_s update_elapsed_s snapshot_elapsed_s "
        "update_excl_snapshot_s memory_llm_calls embedding_calls rerank_calls judge_calls"
    ).split()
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
        qa = cost["by_kind"]["qa"]["count"]
        execution = cost["by_kind"]["execution"]["count"]
        total = memory_metrics(cost["total"])
        rows.append(
            dict(
                stream=slug,
                status="complete",
                qa=qa,
                qa_correct=cost["qa_correct"],
                qa_accuracy=cost["qa_correct"] / qa,
                execution=execution,
                successes=cost["execution_successes"],
                success_rate=cost["execution_successes"] / execution,
                **{k: total.get(k) for k in metrics},
                known_agent_tokens=cost.get("known_agent_tokens", total.get("agent_tokens")),
                agent_tokens_covered=cost.get(
                    "agent_tokens_covered",
                    qa + execution if total.get("agent_tokens") is not None else None,
                ),
                agent_token_coverage=cost.get(
                    "agent_token_coverage", 1 if total.get("agent_tokens") is not None else None
                ),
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
