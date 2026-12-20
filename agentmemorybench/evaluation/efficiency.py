"""Account for mixed-stream costs and compare a completed run to matched B0."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from ..memories.ace.memory import RECOVERY_FIELDS
from ..memories.awm.memory import METRICS as AWM_FIELDS
from ..memories.base import MemoryUsage
from ..memories.everos.memory import ATOMIC_FIELDS

RECORDED_COUNTERS = (*RECOVERY_FIELDS, *AWM_FIELDS, *ATOMIC_FIELDS)


def _total(values):
    values = list(values)
    return None if None in values else sum(values)


TOKEN_FIELDS = dict(
    input_tokens="inputTokens",
    output_tokens="outputTokens",
    cache_read_input_tokens="cacheReadInputTokens",
    cache_creation_input_tokens="cacheCreationInputTokens",
)


def agent_usage(cli, trace_path=None):
    """Select one complete source. Never sum CLI totals with the corresponding requests."""
    trace = None
    if not cli and trace_path and trace_path.is_file():
        trace = json.loads(trace_path.read_bytes())
        cli = trace.get("cli") or {}
    usage = cli.get("usage") or {}
    counts = {k: usage.get(k) for k in TOKEN_FIELDS}
    if None not in counts.values():
        return counts, "cli"
    models = cli.get("modelUsage")
    if models:
        totals = {k: _total(m.get(alt) for m in models.values()) for k, alt in TOKEN_FIELDS.items()}
        if None not in totals.values():
            return totals, "modelUsage"
    if trace is not None or (trace_path and trace_path.is_file()):
        if trace is None:
            trace = json.loads(trace_path.read_bytes())
        turns = trace.get("turns")
        if (
            trace.get("capture") == "messages-v1"
            and turns
            and all(
                t.get("http_status") == 200 and not t.get("capture_error") and t.get("usage")
                for t in turns
            )
        ):
            totals = {k: _total(t["usage"].get(k) for t in turns) for k in TOKEN_FIELDS}
            if None not in totals.values():
                return totals, "proxy"
    return counts, "incomplete"


def token_coverage(tokens):
    known = [x for x in tokens if x is not None]
    return dict(
        known_agent_tokens=sum(known) if known else None,
        agent_tokens_covered=len(known),
        agent_token_coverage=len(known) / len(tokens) if tokens else None,
    )


def reported_coverage(report, targets):
    """Old cost reports lack partial counts. Never infer zero coverage from a missing total."""
    total = report["total"].get("agent_tokens")
    covered = report.get("agent_tokens_covered", targets if total is not None else None)
    return dict(
        known_agent_tokens=report.get("known_agent_tokens", total),
        agent_tokens_covered=covered,
        agent_token_coverage=covered / targets if covered is not None and targets else None,
    )


def event_cost(
    record: dict,
    cli: dict | None,
    search: MemoryUsage,
    update: MemoryUsage,
    judge: dict,
    trace_path: Path | None = None,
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
    if cli is None and record.get("kind") not in ("qa", "execution"):
        counts = dict.fromkeys(TOKEN_FIELDS, 0)
    else:
        counts, source = agent_usage(cli or {}, trace_path)
        record["agent_usage_source"] = source
    cost.update({f"agent_{k}": v for k, v in counts.items()})
    cost["agent_tokens"] = _total(counts.values())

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
            # Recovery and parser counters cover instrumented events only.
            key: _total(
                row["cost"].get(key, 0 if key in RECORDED_COUNTERS else None) for row in rows
            )
            for key in dict.fromkeys(key for row in rows for key in row["cost"])
        }
        return {
            "count": len(rows),
            "total": totals,
            "mean": {k: v / len(rows) if v is not None else None for k, v in totals.items()},
        }

    totals = group(records)["total"] if records else {}
    tokens = [r["cost"].get("agent_tokens") for r in records if r["kind"] in ("qa", "execution")]
    targets = len(tokens)
    return {
        **token_coverage(tokens),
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
