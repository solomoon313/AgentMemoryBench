import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from agentmemorybench import batch, runner
from agentmemorybench.memories.base import MemoryEvent, MemoryQuery, MemoryUsage
from agentmemorybench.memories.chunk_rag.memory import ChunkRAG
from agentmemorybench.memories.retrieval import RetrievalMemory, history_text
from agentmemorybench.memories.streamicl.memory import StreamICL


@pytest.fixture
def tokenizer(tmp_path):
    lib = pytest.importorskip("tokenizers")
    encoder = lib.Tokenizer(lib.models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    encoder.pre_tokenizer = lib.pre_tokenizers.WhitespaceSplit()
    path = tmp_path / "tokenizer.json"
    encoder.save(str(path))
    return path, encoder


def test_index_keys_feedback_and_cross_domain_recall(tokenizer):
    _, encoder = tokenizer
    event = MemoryEvent(
        0,
        "dbbench-std",
        "execution",
        [
            dict(role="user", content="count the results"),
            dict(
                role="assistant",
                tool_calls=[{"function": dict(name="sql", arguments='{"query":"SELECT"}')}],
            ),
            dict(role="tool", content="x " * 520 + "needle"),
        ],
        feedback=0,
    )
    keys = []

    def embed(*, model, input, encoding_format):
        keys.extend(input)
        rows = [
            SimpleNamespace(index=i, embedding=[3, 0] if "needle" in x else [0, 7])
            for i, x in enumerate(input)
        ]
        return SimpleNamespace(data=rows[::-1], usage=SimpleNamespace(prompt_tokens=10))

    api = SimpleNamespace(embeddings=SimpleNamespace(create=embed))
    whole, chunks = StreamICL(encoder, 4096), ChunkRAG(encoder, 4096)
    whole.api = chunks.api = api
    usage = MemoryUsage()
    whole.update(event, usage=usage)
    assert keys == ["count the results"] and usage.actual_writes == 1
    chunks.update(event, usage=usage)
    assert "".join(keys[1:]) == history_text(event)
    assert usage.actual_writes == 2 and usage.embedding_calls == 2
    query = MemoryQuery(1, "locomo", "needle")
    (example,) = whole.search(query, usage=usage)
    assert 'sql({"query":"SELECT"})' in example.content and "needle" in example.content
    assert "feedback=0" in example.content and example.chunk is None
    hits = chunks.search(query, usage=usage)
    assert [(h.chunk, h.score) for h in hits] == [(1, 1.0), (0, 0.0)]
    assert "needle" in hits[0].content and "SELECT" not in hits[0].content
    assert all(h.source_positions == (0,) and "feedback=0" in h.content for h in hits)
    assert usage.embedding_tokens == 40
    assert not chunks.search(MemoryQuery(0, "locomo", "needle"), usage=MemoryUsage())


@pytest.mark.parametrize("method", [StreamICL, ChunkRAG])
def test_joint_payload_limit_and_isolation(tokenizer, method):
    _, encoder = tokenizer
    bank = method(encoder, 12)
    bank.embed = lambda texts, usage: [[1]] * len(texts)
    for i in range(3):
        bank.update(
            MemoryEvent(i, "locomo", "session", [dict(role="user", content=f"day {i} a b c d")]),
            usage=MemoryUsage(),
        )
    query = MemoryQuery(3, "os-std", "day")
    hits = bank.search(query, usage=MemoryUsage())
    assert [h.truncated for h in hits] == [False, True]
    payload = "\n\n".join(h.content for h in hits)
    assert len(encoder.encode(payload).ids) == 12
    assert not method(encoder, 12).search(query, usage=MemoryUsage())


@pytest.mark.parametrize("method", ["streamicl", "chunk-rag"])
def test_embedding_outage_resumes_after_grade(tokenizer, tmp_path, monkeypatch, method):
    path, _ = tokenizer
    events = [
        dict(kind="session", session=1, text="dialogue fact"),
        dict(kind="qa", question="first?", qa_id="a"),
        dict(kind="qa", question="second?", qa_id="b"),
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(task="db", history=6, seed=1, events=events)))
    (tmp_path / "questions.jsonl").write_text("secret-reference")
    calls, grades, keys = [], [], []

    def embed(self, texts, usage):
        keys.extend(texts)
        if len(keys) == 3:
            raise RuntimeError("embedding offline")
        usage.add_embedding(5)
        return [[1]] * len(texts)

    def answer(session, *, memory, **kwargs):
        calls.append(memory)
        return dict(result="guess", exit_code=0, is_error=False)

    def grade(prediction, *, usage):
        grades.append(prediction["qa_id"])
        usage["judge_calls"] = 1
        return dict(llm_score=0, answer="secret-reference")

    monkeypatch.setenv("SILICONFLOW_API_KEY", "private-test-key")
    monkeypatch.setattr(RetrievalMemory, "embed", embed)
    monkeypatch.setattr(runner, "online_judge", lambda _: nullcontext(grade))
    monkeypatch.setattr(runner, "run_claude", answer)
    run = tmp_path / "runs"
    settings = dict(model="test", memory=method, judge=True, tokenizer=path, resume_dir=run)
    with pytest.raises(RuntimeError, match="embedding offline"):
        runner.run_stream(manifest, tmp_path, None, **settings)
    runner.run_stream(manifest, tmp_path, None, **settings)
    assert grades == ["a", "b"] and len(calls) == 2
    assert keys.count("dialogue fact") == 1
    assert "dialogue fact" in calls[0] and "guess" not in calls[0]
    assert "feedback=0" in calls[1] and "guess" in calls[1]
    assert "secret-reference" not in str(calls + keys)
    assert "private-test-key" not in (run / "manifest.json").read_text()
    records = list(map(json.loads, (run / "events.jsonl").read_text().splitlines()))
    assert [r["read_positions"] for r in records] == [[], [0], [0, 1]]
    total = json.loads((run / "cost.json").read_text())["total"]
    assert total["embedding_tokens"] == 25 and total["actual_writes"] == 3
    assert total["judge_calls"] == 2 and total["memory_llm_tokens"] == 0
    with pytest.raises(ValueError, match="Different plan"):
        runner.run_stream(manifest, tmp_path, None, memory_tokens=100, **settings)


def test_pair_reuses_b0_without_controller(tmp_path, monkeypatch):
    source = tmp_path / "b0" / "smoke"
    slug = "db/seed-1/locomo-6"
    plan = source / "plans" / slug
    plan.mkdir(parents=True)
    (plan / "manifest.json").write_text("identical plan")
    (plan / "questions.jsonl").write_text("same labels")
    (source / "batch.json").write_text(
        json.dumps(dict(settings=dict(suite="smoke", seeds=[1]), streams=[slug]))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch",
            "smoke",
            "--memory",
            "streamicl",
            "chunk-rag",
            "--output",
            str(tmp_path),
            "--plans-from",
            str(source),
            "--plan-only",
        ],
    )
    batch.main()
    root = tmp_path / "smoke"
    assert (root / "plans" / slug / "manifest.json").read_text() == "identical plan"
    assert (root / "plans" / slug / "questions.jsonl").read_text() == "same labels"
    settings = json.loads((root / "batch.json").read_text())["settings"]
    assert settings["memory"] == ["streamicl", "chunk-rag"]
