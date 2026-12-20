import json

import pytest

from agentmemorybench import runner
from agentmemorybench.evaluation.efficiency import compare, event_cost
from agentmemorybench.execution import event as event_module
from agentmemorybench.memories import runtime
from agentmemorybench.memories.base import MemoryItem, MemoryUsage


def test_multiple_models_and_missing_usage():
    usage = MemoryUsage()
    usage.add_llm(5, 3)
    usage.add_llm(None, 7)
    usage.add_embedding(None)
    usage.add_embedding(10)
    model = dict(inputTokens=9, outputTokens=2, cacheReadInputTokens=4, cacheCreationInputTokens=1)
    cli = {"modelUsage": {"a": model, "b": model}, "agent_elapsed_s": 0.6}
    row = dict(kind="qa", elapsed_s=4, update_elapsed_s=1, judge_elapsed_s=2)
    cost = event_cost(row, cli, usage, MemoryUsage(), {})
    assert cost["agent_tokens"] == 32
    assert cost["search_llm_calls"] == cost["search_embedding_calls"] == 2
    assert cost["search_llm_output_tokens"] == 10
    assert cost["search_llm_input_tokens"] is None
    assert cost["embedding_tokens"] is cost["inference_tokens"] is cost["actual_writes"] is None
    assert cost["elapsed_excl_judge_s"] == 2


@pytest.mark.parametrize("use_tokenizer", [False, True])
def test_stream_accounting_and_paired_delta(tmp_path, monkeypatch, use_tokenizer):
    tokenizer = None
    if use_tokenizer:
        lib = pytest.importorskip("tokenizers")
        tokenizer = tmp_path / "tokenizer.json"
        encoder = lib.Tokenizer(lib.models.WordLevel({"two": 0, "words": 1}))
        encoder.pre_tokenizer = lib.pre_tokenizers.Whitespace()
        encoder.save(str(tokenizer))

    manifest = tmp_path / "plan.json"
    events = [
        dict(kind="session", session=1, text="two words"),
        dict(kind="qa", qa_id="one", question="What?"),
    ]
    manifest.write_text(json.dumps(dict(task="db", seed=1, history=6, events=events)))

    def answer(session, *, memory, **kwargs):
        usage = dict(
            input_tokens=30,
            output_tokens=4,
            cache_read_input_tokens=6,
            cache_creation_input_tokens=2,
        )
        return dict(
            result="prediction",
            exit_code=0,
            is_error=False,
            usage=usage,
            modelUsage={"a": {"inputTokens": 999}},
            agent_elapsed_s=0.1,
        )

    monkeypatch.setattr(event_module, "run_claude", answer)
    baseline = runner.run_stream(manifest, tmp_path, None, model="local", memory="none")

    class Metered:
        def search(self, query, *, usage):
            usage.add_embedding(4)
            return [MemoryItem("two words", (0,))]

        def update(self, event, *, usage):
            if event.kind == "session":
                usage.add_llm(10, 5)
                usage.add_embedding(6)
                usage.actual_writes = 2
            else:
                usage.actual_writes = 0

    monkeypatch.setattr(runtime, "NoMemory", Metered)
    run = runner.run_stream(
        manifest, tmp_path, None, model="local", memory="none", tokenizer=tokenizer
    )
    report = json.loads((run / "cost.json").read_text())
    session, qa = map(json.loads, (run / "events.jsonl").read_text().splitlines())
    assert session["written"] and not qa["written"]
    assert session["cost"]["search_calls"] == 0
    assert qa["cost"]["retrieved_items"] == 1 and qa["read_positions"] == [0]
    assert qa["cost"]["injected_tokens"] == (2 if use_tokenizer else None)
    assert report["by_kind"]["session"]["total"]["update_llm_calls"] == 1
    assert report["by_kind"]["qa"]["mean"]["agent_tokens"] == 42
    assert report["total"]["actual_writes"] == 2
    assert report["per_target"]["inference_tokens"] == 57
    assert report["per_target"]["embedding_tokens"] == 10
    assert compare(run, baseline)["total"]["inference_tokens"] == 15
    data = json.loads((run / "manifest.json").read_text())
    data["seed"] = 2
    (run / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="seed"):
        compare(run, baseline)


def test_memory_timing_and_legacy_costs():
    from agentmemorybench.evaluation.efficiency import memory_metrics, summarize

    row = dict(elapsed_s=5, search_elapsed_s=0.2, update_elapsed_s=3)
    search = MemoryUsage(rerank_calls=1, rerank_tokens=41)
    search.add_embedding(7)
    update = MemoryUsage(snapshot_elapsed_s=0.75, actual_writes=2)
    update.add_llm(9, 3)
    update.add_embedding(15)
    cost = event_cost(row, None, search, update, {})
    assert cost["update_excl_snapshot_s"] == 2.25
    assert cost["memory_llm_calls"] == 1 and cost["embedding_calls"] == 2
    assert cost["rerank_calls"] == 1 and cost["rerank_tokens"] == 41

    legacy = {k: v for k, v in cost.items() if "snapshot" not in k and "rerank" not in k}
    assert memory_metrics(legacy)["update_excl_snapshot_s"] is None
    legacy.update(update_llm_calls=0, memory_llm_tokens=0)
    old = memory_metrics(legacy)
    assert old["snapshot_elapsed_s"] == 0 and old["update_excl_snapshot_s"] == 3
    assert old["rerank_tokens"] == 0
    totals = summarize([dict(kind="qa", cost=c) for c in (old, cost)])["total"]
    assert totals["rerank_tokens"] == 41 and totals["memory_llm_calls"] == 1
    assert totals["update_excl_snapshot_s"] == 5.25


def test_everos_atomic_recovery_report_with_old_checkpoint(tmp_path):
    import csv

    from agentmemorybench import batch
    from agentmemorybench.evaluation.efficiency import summarize

    rows = []
    for kind in ("qa", "execution"):
        row = dict(kind=kind, reward=1, elapsed_s=2, update_elapsed_s=1)
        row["cost"] = event_cost(
            row, None, MemoryUsage(), MemoryUsage(actual_writes=1), dict(judge_calls=0)
        )
        rows.append(row)
    rows[1]["cost"].update(
        everos_atomic_timeout_count=1,
        everos_atomic_fallback_calls=1,
        everos_atomic_fallback_tokens=1509,
    )
    report = summarize(rows)
    report.update(qa_correct=1, execution_successes=1, wall_elapsed_s=7)
    path = tmp_path / "runs/everos/os"
    path.mkdir(parents=True)
    (path / "cost.json").write_text(json.dumps(report))
    batch.report(tmp_path, ["everos/os"])
    with (tmp_path / "summary.csv").open() as file:
        record = next(csv.DictReader(file))
    assert record["everos_atomic_timeout_count"] == record["everos_atomic_fallback_calls"] == "1"
    assert record["everos_atomic_fallback_tokens"] == "1509"


def test_xskill_report_and_status(tmp_path):
    import csv
    from collections import Counter

    from agentmemorybench import batch, status
    from agentmemorybench.evaluation.efficiency import summarize
    from agentmemorybench.memories.xskill.memory import METRICS

    rows = []
    stats = Counter()
    for kind in ("session", "qa", "execution"):
        row = dict(kind=kind, reward=1, elapsed_s=2, update_elapsed_s=1)
        update = MemoryUsage(actual_writes=int(kind == "session"))
        update.add_llm(3, 7)
        cost = event_cost(row, None, MemoryUsage(), update, dict(judge_calls=0))
        cost.update(dict.fromkeys(METRICS, 0))
        cost.update(
            split_calls=1,
            split_tokens=10,
            split_elapsed_s=0.5,
            skills_published=update.actual_writes,
            skill_available_targets=int(kind != "session"),
            skill_invoked_targets=int(kind == "qa"),
            skill_loaded_targets=int(kind == "qa"),
            skill_invocations=2 * int(kind == "qa"),
            skill_loads=int(kind == "qa"),
        )
        row["cost"] = cost
        status.count_event(stats, row)
        rows.append(row)
    report = summarize(rows)
    report.update(qa_correct=1, execution_successes=1, wall_elapsed_s=7)
    path = tmp_path / "runs/xskill/db"
    path.mkdir(parents=True)
    (path / "cost.json").write_text(json.dumps(report))
    batch.report(tmp_path, ["xskill/db"])
    with (tmp_path / "summary.csv").open() as file:
        record = next(csv.DictReader(file))
    assert record["split_tokens"] == "30" and record["skill_available_targets"] == "2"
    assert record["skill_loads"] == "1" and record["skill_invocations"] == "2"
    text = "\n".join(status.pooled_metrics({"xskill": stats, "reme": Counter()}))
    assert "### ReMe" in text and "| split | 3 | 30 | 1.50 |" in text
    assert "invoked on 1/2 eligible targets" in text and "successful body loads 1/2 calls" in text


def test_memory_report_includes_timings_and_calls(tmp_path):
    import csv

    from agentmemorybench import batch
    from agentmemorybench.evaluation.efficiency import summarize

    root = tmp_path / "runs" / "mem0"
    root.mkdir(parents=True)
    rows = []
    for kind in ("session", "qa", "execution"):
        row = dict(kind=kind, elapsed_s=2, update_elapsed_s=1)
        search = MemoryUsage()
        if kind != "session":
            row["search_elapsed_s"] = 0.25
            search.rerank_calls = 1
            search.rerank_tokens = 50
        update = MemoryUsage(snapshot_elapsed_s=0.125, actual_writes=1)
        update.add_llm(8, 2)
        update.add_embedding(7)
        rows.append(
            dict(kind=kind, cost=event_cost(row, None, search, update, dict(judge_calls=0)))
        )
    report = summarize(rows)
    report.update(qa_correct=1, execution_successes=0, wall_elapsed_s=7)
    (root / "cost.json").write_text(json.dumps(report))
    batch.report(tmp_path, ["mem0"])
    with (tmp_path / "summary.csv").open() as file:
        record = next(csv.DictReader(file))
    assert record["search_calls"] == "2" and record["update_calls"] == "3"
    assert record["memory_llm_calls"] == "3" and record["embedding_calls"] == "3"
    assert record["rerank_calls"] == "2" and record["rerank_tokens"] == "100"
    assert float(record["search_elapsed_s"]) == 0.5
    assert float(record["update_excl_snapshot_s"]) == 2.625
    assert float(record["snapshot_elapsed_s"]) == 0.375
    assert report["per_target"]["memory_llm_tokens"] == 15
