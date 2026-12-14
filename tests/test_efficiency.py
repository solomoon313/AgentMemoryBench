import json

import pytest

from agentmemorybench import runner
from agentmemorybench.evaluation.efficiency import compare, event_cost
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

    monkeypatch.setattr(runner, "run_claude", answer)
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

    monkeypatch.setattr(runner, "NoMemory", Metered)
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
