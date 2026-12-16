"""Account for mixed-stream costs and compare a completed run to matched B0."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..memories.base import MemoryUsage


def _total(values):
    values = list(values)
    return None if None in values else sum(values)


def event_cost(
    record: dict,
    cli: dict | None,
    search: MemoryUsage,
    update: MemoryUsage,
    judge: dict,
) -> dict:
    """Normalize one event. Sessions consume memory resources but run no agent."""
    cost = {
        "elapsed_s": record["elapsed_s"],
        "agent_elapsed_s": cli.get("agent_elapsed_s") if cli is not None else 0,
        "action_count": record.get("actions", 0),
        "search_calls": int("search_elapsed_s" in record),
        "update_calls": 1,
        "actual_writes": update.actual_writes,
        "search_elapsed_s": record.get("search_elapsed_s", 0),
        "update_elapsed_s": record["update_elapsed_s"],
        "retrieved_items": record.get("retrieved_items", 0),
        "retrieved_tokens": record.get("retrieved_tokens", 0),
        "injected_items": record.get("injected_items", 0),
        "injected_tokens": record.get("injected_tokens", 0),
        "truncated_tokens": record.get("truncated_tokens", 0),
        "truncated_searches": int(record.get("truncated", False)),
        "judge_elapsed_s": record.get("judge_elapsed_s", 0),
        **judge,
    }
    # Claude reports the same work in two formats. Use exactly one.
    usage = cli.get("usage") if cli is not None else None
    models = cli.get("modelUsage") if cli is not None else None
    fields = {
        "input_tokens": "inputTokens",
        "output_tokens": "outputTokens",
        "cache_read_input_tokens": "cacheReadInputTokens",
        "cache_creation_input_tokens": "cacheCreationInputTokens",
    }
    for key, alt in fields.items():
        if usage or not models:
            value = (usage or {}).get(key)
        else:
            value = _total(m.get(alt) for m in models.values())
        cost[f"agent_{key}"] = value if cli is not None else 0
    cost["agent_tokens"] = _total(cost[f"agent_{key}"] for key in fields)

    for phase, counters in (("search", search), ("update", update)):
        for key, value in asdict(counters).items():
            if key not in ("actual_writes", "snapshot_elapsed_s"):
                cost[f"{phase}_{key}"] = value
    cost["memory_llm_tokens"] = _total(
        cost[f"{phase}_llm_{side}_tokens"]
        for phase in ("search", "update")
        for side in ("input", "output")
    )
    cost["embedding_tokens"] = _total([search.embedding_tokens, update.embedding_tokens])
    cost["snapshot_elapsed_s"] = update.snapshot_elapsed_s
    # The memory payload is already part of agent input. Judge and embeddings
    # are reported separately from generative inference.
    cost["inference_tokens"] = _total([cost["agent_tokens"], cost["memory_llm_tokens"]])
    cost["elapsed_excl_judge_s"] = round(cost["elapsed_s"] - cost["judge_elapsed_s"], 6)
    return memory_metrics(cost)


def memory_metrics(cost: dict) -> dict:
    """Unify current and pre-Mem0 event costs, including older saved totals."""
    if "update_excl_snapshot_s" in cost:
        return cost
    result = cost.copy()
    # Older B0/B1/B2 did not use reranking. Old Mem0 snapshots were untimed.
    for phase in ("search", "update"):
        for unit in ("tokens", "calls"):
            result.setdefault(f"{phase}_rerank_{unit}", 0)
    for service, field in (
        ("llm", "memory_llm_calls"),
        ("embedding", "embedding_calls"),
        ("rerank", "rerank_calls"),
    ):
        result[field] = _total(
            result.get(f"{phase}_{service}_calls") for phase in ("search", "update")
        )
    result.setdefault(
        "rerank_tokens", _total([result["search_rerank_tokens"], result["update_rerank_tokens"]])
    )
    result.setdefault("snapshot_elapsed_s", 0 if result["memory_llm_calls"] == 0 else None)
    update, snapshot = result.get("update_elapsed_s"), result["snapshot_elapsed_s"]
    result["update_excl_snapshot_s"] = (
        round(update - snapshot, 6) if update is not None and snapshot is not None else None
    )
    return result


def summarize(records: list[dict]) -> dict:
    """Charge all session learning to the QA and execution targets in this stream."""

    def group(rows):
        totals = {
            key: _total(row["cost"].get(key) for row in rows)
            for key in dict.fromkeys(key for row in rows for key in row["cost"])
        }
        return {
            "count": len(rows),
            "total": totals,
            "mean": {k: v / len(rows) if v is not None else None for k, v in totals.items()},
        }

    totals = group(records)["total"] if records else {}
    targets = sum(r["kind"] != "session" for r in records)
    return {
        "events": len(records),
        "targets": targets,
        "truncation_rate": totals.get("truncated_searches", 0) / totals["search_calls"]
        if totals.get("search_calls")
        else 0,
        "total": totals,
        "per_target": {
            k: v / targets if targets and v is not None else None for k, v in totals.items()
        },
        "by_kind": {
            kind: group([r for r in records if r["kind"] == kind])
            for kind in sorted({r["kind"] for r in records})
        },
    }


def compare(run: Path, baseline: Path) -> dict:
    """Signed differences, method minus B0, for the same plan and agent settings."""
    current, base = [
        json.loads((p / "manifest.json").read_text(encoding="utf-8")) for p in (run, baseline)
    ]
    if base["memory"] != "none":
        raise ValueError("The baseline must be a No Memory run")
    for key in (
        "task",
        "history",
        "seed",
        "events",
        "model",
        "effort",
        "timeout",
        "judge",
        "judge_model",
    ):
        if current[key] != base[key]:
            raise ValueError(f"Cannot compare runs with different {key}")
    a, b = [json.loads((p / "cost.json").read_text(encoding="utf-8")) for p in (run, baseline)]
    result = {"baseline": str(baseline), "memory": current["memory"]}
    for section in ("total", "per_target"):
        left, right = memory_metrics(a[section]), memory_metrics(b[section])
        result[section] = {
            key: value - right[key] if None not in (value, right.get(key)) else None
            for key, value in left.items()
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.run, args.baseline), indent=2))
