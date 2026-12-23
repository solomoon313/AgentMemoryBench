import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from agentmemorybench import batch, runner
from agentmemorybench.checkpoints import worker_turns
from agentmemorybench.execution import event as event_module
from agentmemorybench.memories.base import MemoryEvent, MemoryQuery, MemoryUsage
from agentmemorybench.memories.budget import pack_memory
from agentmemorybench.memories.chunk_rag.memory import ChunkRAG
from agentmemorybench.memories.recent_context import RecentContext
from agentmemorybench.memories.registry import settings_for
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


def test_recent_context_all_events_and_suffix(tokenizer):
    path, encoder = tokenizer
    settings = settings_for("recent-context", path, 16384, "siliconflow")
    assert "retrieval" not in settings and settings["recent-context"]["memory_tokens"] == 16384
    bank = RecentContext(encoder, 16384)
    usage = MemoryUsage()
    query = MemoryQuery(0, "locomo", "not a search key")
    assert bank.search(query, usage=usage) == []
    for i, (kind, text, score) in enumerate(
        [
            ("session", "earliest", None),
            ("qa", "incorrect", 0),
            ("execution", "latest", 1),
            ("session", "future", None),
        ]
    ):
        bank.update(
            MemoryEvent(
                i, "db" if i == 2 else "locomo", kind, [dict(role="user", content=text)], score
            ),
            usage=usage,
        )
    items = bank.search(MemoryQuery(3, "locomo", "earliest"), usage=usage)
    assert items == bank.search(MemoryQuery(3, "db", "latest"), usage=usage)
    assert pack_memory(items, encoder, 16384, {}, recent=True) == (
        "[locomo session]\nearliest\n\n[locomo qa feedback=0]\nuser: incorrect"
        "\n\n[db execution feedback=1]\nuser: latest"
    )
    record = {}
    assert pack_memory(items, encoder, 6, record, recent=True) == (
        "incorrect\n\n[db execution feedback=1]\nuser: latest"
    )
    assert record["read_positions"] == [1, 2]
    assert [x["injected"] for x in record["retrieval"]] == [False, True, True]
    assert [x["truncated"] for x in record["retrieval"]] == [False, True, False]
    assert usage.embedding_calls == usage.llm_calls == usage.rerank_calls == 0
    assert all("vector" not in e for e in bank.entries)


def test_recent_online_uses_newest_text_on_resume(tokenizer, tmp_path, monkeypatch):
    path, _ = tokenizer
    events = []
    for i in range(5):
        events.append(dict(kind="session", session=i, text=f"older text 最近 {i}"))
        events.append(dict(kind="qa", question="older", qa_id=str(i)))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(task="balanced-5", seed=1, history=6, events=events)))
    seen = []

    def answer(*args, **kwargs):
        seen.append(kwargs["memory"])
        return dict(result="reply", exit_code=0, is_error=False)

    monkeypatch.setattr(event_module, "run_claude", answer)
    monkeypatch.setattr(RetrievalMemory, "embed", lambda *a: pytest.fail("unexpected embedding"))
    kwargs = dict(
        memory="recent-context",
        model="test",
        resume_dir=tmp_path / "run",
        tokenizer=path,
        memory_tokens=2,
        embedding_backend="siliconflow",
    )
    runner.run_stream(plan, tmp_path, None, **kwargs)
    runner.run_stream(plan, tmp_path, None, **kwargs)
    assert seen == [f"最近 {i}" for i in range(5)]
    with pytest.raises(ValueError, match="Different plan"):
        runner.run_stream(plan, tmp_path, None, **dict(kwargs, memory_tokens=3))


def test_recent_context_16k(tokenizer):
    _, encoder = tokenizer
    bank = RecentContext(encoder, 16384)
    usage = MemoryUsage()
    text = " ".join(str(i) for i in range(20000))
    bank.update(MemoryEvent(0, "locomo", "session", [{"content": text}]), usage=usage)
    all_text = "\n\n".join(e["content"] for e in bank.entries)
    items = bank.search(MemoryQuery(1, "os", "0"), usage=usage)
    record = {}
    payload = pack_memory(items, encoder, 16384, record, recent=True)
    assert record["injected_tokens"] == len(encoder.encode(payload).ids) == 16384
    assert all_text.endswith(payload) and payload.endswith("19999")
    assert record["truncated"] and items[-1].chunk == 39


def test_recent_byte_boundary():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from agentmemorybench.memories.base import MemoryItem

    encoder = Tokenizer(
        models.BPE({c: i for i, c in enumerate(pre_tokenizers.ByteLevel.alphabet())}, [])
    )
    encoder.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    record = {}
    items = [MemoryItem("abc你好", (1,))]
    assert pack_memory(items, encoder, 4, record, recent=True) == "好"
    assert record["injected_tokens"] == 3 and record["read_positions"] == [1]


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
        feedback=1,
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
    whole, chunks = StreamICL(encoder), ChunkRAG(encoder)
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
    assert "feedback=1" in example.content and example.chunk is None
    hits = chunks.search(query, usage=usage)
    assert [(h.chunk, h.score) for h in hits] == [(1, 1.0), (0, 0.0)]
    assert "needle" in hits[0].content and "SELECT" not in hits[0].content
    assert all(h.source_positions == (0,) and "feedback=1" in h.content for h in hits)
    assert usage.embedding_tokens == 40
    assert not chunks.search(MemoryQuery(0, "locomo", "needle"), usage=MemoryUsage())


def test_embedding_backend(tokenizer, monkeypatch):
    _, encoder = tokenizer
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=SimpleNamespace))
    monkeypatch.setenv("SILICONFLOW_API_KEY", "judge-key")
    local = StreamICL(encoder).api
    assert local.max_retries == 0
    assert local.base_url == "http://127.0.0.1:18081/v1" and local.api_key == "local"
    cloud = ChunkRAG(encoder, "siliconflow").api
    assert cloud.base_url == "https://api.siliconflow.cn/v1" and cloud.api_key == "judge-key"


def test_write_policy_and_top_k(tokenizer):
    _, encoder = tokenizer
    for bank, k in [(StreamICL(encoder), 4), (ChunkRAG(encoder), 8)]:
        bank.embed = lambda texts, usage: [[1]] * len(texts)
        for i, feedback in enumerate([0, 0.5, None, 1, 1]):
            kind = "qa" if i in (0, 2, 3) else "execution"
            usage = MemoryUsage()
            bank.update(
                MemoryEvent(i, "task", kind, [dict(content="text", role="user")], feedback),
                usage=usage,
            )
            assert usage.actual_writes == int(isinstance(bank, ChunkRAG) or feedback == 1)
        for i in range(5, 14):
            bank.update(
                MemoryEvent(i, "locomo", "session", [dict(content="session")]), usage=MemoryUsage()
            )
        hits = bank.search(MemoryQuery(14, "locomo", "query"), usage=MemoryUsage())
        assert len(hits) == k
        assert hits[0].source_positions == ((3,) if k == 4 else (0,))


@pytest.mark.parametrize("method", [StreamICL, ChunkRAG])
def test_joint_payload_limit_and_isolation(tokenizer, method):
    _, encoder = tokenizer
    bank = method(encoder)
    bank.embed = lambda texts, usage: [[1]] * len(texts)
    for i in range(3):
        bank.update(
            MemoryEvent(i, "locomo", "session", [dict(role="user", content=f"day {i} a b c d")]),
            usage=MemoryUsage(),
        )
    query = MemoryQuery(3, "os-std", "day")
    hits = bank.search(query, usage=MemoryUsage())
    assert len(hits) == 3
    record = {}
    assert pack_memory(hits, encoder, 12, record) == hits[0].content
    assert record["retrieved_tokens"] == 24 and record["injected_tokens"] == 8
    assert record["truncated_tokens"] == 16 and record["read_positions"] == [0]
    assert record["truncated"] and not record["retrieval"][1]["injected"]
    assert pack_memory(hits, encoder, 16, record) == "\n\n".join(h.content for h in hits[:2])
    assert record["read_positions"] == [0, 1]
    payload = pack_memory(hits, encoder, 5, record)
    assert len(encoder.encode(payload).ids) == 5 and record["retrieval"][0]["truncated"]
    assert not method(encoder).search(query, usage=MemoryUsage())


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
        if 3 <= len(keys) <= 8:
            raise RuntimeError("embedding offline")
        usage.add_embedding(5)
        return [[1]] * len(texts)

    def answer(session, *, memory, trace, **kwargs):
        trace["initial"] = dict(messages=[dict(role="user", content=memory)])
        calls.append(memory)
        return dict(result="guess", exit_code=0, is_error=False)

    def grade(prediction, *, usage):
        grades.append(prediction["qa_id"])
        usage["judge_calls"] = 1
        return dict(llm_score=1, answer="secret-reference")

    monkeypatch.setenv("SILICONFLOW_API_KEY", "private-test-key")
    monkeypatch.setattr(RetrievalMemory, "embed", embed)
    monkeypatch.setattr(runner, "online_judge", lambda _, **kwargs: nullcontext(grade))
    monkeypatch.setattr(event_module, "run_claude", answer)
    run = tmp_path / "runs"
    settings = dict(model="test", memory=method, judge=True, tokenizer=path, resume_dir=run)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="embedding offline"):
        runner.run_stream(manifest, tmp_path, None, retries=5, **settings)
    assert len(keys) == 8 and grades == ["a"] and len(calls) == 1
    assert not (run / "cost.json").exists()
    stored = json.loads((run / "checkpoints" / "000000.done.json").read_text())
    assert stored["entries"][0]["vector"] == [1]
    assert "dialogue fact" in stored["entries"][0]["content"]
    runner.run_stream(manifest, tmp_path, None, **settings)
    assert grades == ["a", "b"] and len(calls) == 2
    assert keys.count("dialogue fact") == 1
    assert "dialogue fact" in calls[0] and "guess" not in calls[0]
    assert "feedback=1" in calls[1] and "guess" in calls[1]
    assert "secret-reference" not in str(calls + keys)
    assert "private-test-key" not in (run / "manifest.json").read_text()
    records = list(map(json.loads, (run / "events.jsonl").read_text().splitlines()))
    assert [r["read_positions"] for r in records] == [[], [0], [0, 1]]
    for r, expected in zip(records[1:], calls, strict=True):
        trace = json.loads((run / r["trace"]).read_text(encoding="utf8"))
        assert trace["initial"]["messages"][0]["content"] == expected
        assert "secret-reference" not in str(trace)
    assert len(list((run / "traces" / "qa").glob("*.json"))) == 2
    total = json.loads((run / "cost.json").read_text())["total"]
    assert total["embedding_tokens"] == 25 and total["actual_writes"] == 3
    assert total["judge_calls"] == 2 and total["memory_llm_tokens"] == 0
    with pytest.raises(ValueError, match="Different plan"):
        runner.run_stream(manifest, tmp_path, None, memory_tokens=100, **settings)


@pytest.mark.parametrize("reward", [0, 1])
@pytest.mark.parametrize("captured", [False, True])
def test_resume_terminal_trace_before_memory_update(
    tokenizer, tmp_path, monkeypatch, reward, captured
):
    path, _ = tokenizer
    task = "alfworld-std"
    plan = tmp_path / "manifest.json"
    events = [
        dict(kind="session", session=1, text="a previous session"),
        dict(kind="execution", task=task, index=53),
    ]
    plan.write_text(json.dumps(dict(task="alfworld", history=6, seed=1, events=events)))
    root = tmp_path / "run"

    def interrupted(*args, **kwargs):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(event_module, "run_episode", interrupted)
    monkeypatch.setattr(RetrievalMemory, "embed", lambda self, texts, usage: [[1]] * len(texts))
    settings = dict(memory="streamicl", tokenizer=path, model="test", resume_dir=root)
    with pytest.raises(RuntimeError, match="interrupted"):
        runner.run_stream(plan, tmp_path, None, **settings)
    (root / "traces").mkdir()

    def action(name):
        return dict(role="assistant", tool_calls=[dict(function=dict(name=name, arguments="{}"))])

    trace = dict(
        initial=dict(messages=[dict(role="user", content="old memory task")], request_start=11),
        model="test",
        task=task,
        index=53,
        elapsed_s=5,
        cli=dict(result="Done"),
        turns=[
            dict(action=action("unanswered")),
            dict(
                source="skill",
                action=action("Skill"),
                response=dict(messages=[dict(role="user", content="skill text")]),
            ),
            dict(
                action=action("last"), response=dict(status="completed", reward=reward, finish=True)
            ),
        ],
        status="completed",
        reward=reward,
    )
    if captured:
        trace["worker"] = dict(request="task", turns=worker_turns(trace))
        trace["initial"] = dict(
            messages=[dict(role="user", content=[dict(type="text", text="old memory task")])]
        )
        trace["turns"] = [dict(action=dict(role="assistant", content=[]))]
        trace["capture"] = "messages-v1"
    (root / "traces/alfworld-std-53-100.json").write_text(json.dumps(trace))
    runner.run_stream(plan, tmp_path, None, **settings)
    saved = json.loads((root / "checkpoints/000001.done.json").read_text())
    record = saved["record"]
    assert record["restored_terminal_trace"] and record["missing_response_steps"] == [1]
    assert record["reward"] == reward and record["read_positions"] == [0]
    assert record["actions"] == 2
    assert len(saved["entries"]) == reward
    if reward:
        assert "old memory" not in saved["entries"][0]["content"]
        assert "Skill" not in saved["entries"][0]["content"]
        assert "unanswered" not in saved["entries"][0]["content"]
        assert "last" in saved["entries"][0]["content"]


def test_pair_reuses_b0_without_controller(tmp_path, monkeypatch, capsys):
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
    assert json.loads((root / "batch.json").read_text())["plans_from"] == str(source.resolve())
    settings = json.loads((root / "batch.json").read_text())["settings"]
    assert settings["memory"] == ["streamicl", "chunk-rag"]
    assert settings["memory_tokens"] == 16384 and settings["embedding_backend"] == "local"
    # The first real launch after plan-only must still check the source environment.
    monkeypatch.setattr(sys, "argv", sys.argv[:-3] + ["--tokenizer", str(plan / "manifest.json")])
    (source / "protocol.json").write_text('{"qa_max_turns":1}')
    with pytest.raises(SystemExit) as error:
        batch.main()
    assert error.value.code == 2 and not (root / "protocol.json").exists()
    assert "Source protocol mismatch" in capsys.readouterr().err
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "batch",
            "smoke",
            "--output",
            str(tmp_path / "other"),
            "--plans-from",
            str(source),
            "--plan-only",
        ],
    )
    (source / "batch.json").write_text(
        json.dumps(
            dict(settings=dict(suite="smoke", seeds=[1], judge_model="different"), streams=[slug])
        )
    )
    with pytest.raises(SystemExit) as error:
        batch.main()
    assert error.value.code == 2 and not (tmp_path / "other/smoke/batch.json").exists()
    assert "Source batch differs in judge_model" in capsys.readouterr().err


def test_legacy_cli_parse_error_retains_alfworld_limit_and_failed_chunks(
    tokenizer, tmp_path, monkeypatch
):
    token_path, _ = tokenizer
    root = tmp_path / "run"
    (root / "traces").mkdir(parents=True)
    event = dict(kind="execution", task="alfworld-std", index=60)
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(task="alfworld", history=2, seed=1, events=[event])))
    turns = [
        dict(
            action=dict(role="assistant", content=f"action {i}"),
            response=dict(finish=False, status="running", reward=0),
        )
        for i in range(20)
    ]
    trace = dict(
        task="alfworld-std",
        index=60,
        model="test",
        elapsed_s=60,
        initial=dict(messages=[dict(role="user", content="task")]),
        turns=turns,
        error="Unterminated string starting at: line 1 column 164 (char 163)",
    )
    path = root / "traces/alfworld-std-60-123.json"
    from agentmemorybench.checkpoints import terminal_trace

    path.write_text(json.dumps(trace))
    assert terminal_trace(root, event, "test") is None
    turns[-1]["response"].update(status="task error", finish=True)
    path.write_text(json.dumps(trace))
    assert terminal_trace(root, event, "test") is None
    turns[-1]["response"]["status"] = "task limit reached"
    raw = json.dumps(trace)
    path.write_text(raw)
    monkeypatch.setattr(
        event_module, "run_episode", lambda *a, **kw: pytest.fail("unexpected replay")
    )
    monkeypatch.setattr(RetrievalMemory, "embed", lambda self, texts, usage: [[1]] * len(texts))
    runner.run_stream(
        plan,
        tmp_path,
        None,
        model="test",
        memory="chunk-rag",
        tokenizer=token_path,
        resume_dir=root,
    )
    saved = json.loads((root / "checkpoints/000000.done.json").read_text())
    record = saved["record"]
    assert record["restored_terminal_trace"] and record["cli_parse_error"] == trace["error"]
    assert (record["actions"], record["reward"], record["status"]) == (20, 0, "task limit reached")
    assert record["cost"]["agent_tokens"] is None
    assert "feedback=0" in saved["entries"][0]["content"]
    assert path.read_text() == raw
