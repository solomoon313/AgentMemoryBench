"""Exercise induction and resumption without contacting any model provider."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import BoundedSemaphore, Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agentmemorybench import runner, siliconflow
from agentmemorybench.execution import event as event_module
from agentmemorybench.execution.retry import run_stage
from agentmemorybench.memories.awm.memory import AWM, parse_workflows
from agentmemorybench.memories.base import MemoryQuery, MemoryUsage
from scripts.checks.check_awm import example


@pytest.fixture
def service(monkeypatch):
    import openai

    workflow = """## Find maxima
Look up the largest value
execute_sql: inspect <table>
execute_sql: select the maximum of <field>"""
    result = SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop", message=SimpleNamespace(content=workflow + "\n\n" + workflow)
            )
        ],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=25),
    )
    create = Mock(return_value=result)
    monkeypatch.setenv("AWM_SILICONFLOW_API_KEY", "test-memory")
    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kw: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=lambda: None
        ),
    )
    return create


def test_policy_and_retrieval(service, tmp_path, monkeypatch):
    slots = BoundedSemaphore(1)

    def embed(self, texts, usage):
        usage.add_embedding(7)
        return [[1.0, 0.0]] * len(texts)

    monkeypatch.setattr(AWM, "embed", embed)
    event = example()
    with closing(AWM(None, "local", tmp_path, slots)) as bank:
        for skipped in (
            replace(event, kind="qa", task="locomo", feedback=0),
            replace(event, feedback=0.5),
            replace(event, feedback=0),
        ):
            u = MemoryUsage()
            bank.update(skipped, usage=u)
            assert (u.actual_writes, u.llm_calls, u.embedding_calls) == (0, 0, 0)
        for i in range(4):
            bank.update(example(i), usage=MemoryUsage())
        assert not bank.entries
        service.assert_not_called()
        u = MemoryUsage()
        bank.update(replace(example(4), position=5, task="os-std"), usage=u)
        assert (u.actual_writes, u.llm_calls, u.embedding_calls) == (1, 1, 1)
        assert slots.acquire(False)
        slots.release()
        args = service.call_args.kwargs
        assert args["temperature"] == 0 and not args["extra_body"]["enable_thinking"]
        assert len(args["messages"]) == 1 and "response_format" not in args
        content = args["messages"][0]["content"]
        assert "## enter_flight_locations" in content and content.count("SHOW COLUMNS") == 5
        assert "Event #5:" in content and "os-std" not in content
        assert content.index("## find_trip") < content.index("Use only the events below")
        assert content.index("at least two distinct events") < content.index("Event #1:")
        assert "{placeholders}" in content and "return NONE" in content
        assert bank.search(MemoryQuery(5, "locomo", "which?"), usage=MemoryUsage()) == []
        hits = bank.search(MemoryQuery(6, "locomo", "which?"), usage=MemoryUsage())
        assert (
            len(hits) == 1
            and hits[0].source_positions == (0, 1, 2, 3, 5)
            and "Owls" not in hits[0].content
        )
        assert not bank.pending
        assert bank.top_k == 8


def test_locomo_mixed_buffer_resume(service, tmp_path, monkeypatch):
    monkeypatch.setattr(AWM, "embed", lambda self, texts, usage: [[1.0]] * len(texts))
    service.return_value.choices[
        0
    ].message.content = (
        "## resolve_date\nResolve a relative date\nIdentify the speaker\nCheck the session date"
    )

    def event(i, kind):
        messages = [dict(role="user", content=f"dialogue {i}" if kind == "session" else "When?")]
        if kind == "qa":
            messages.append(dict(role="assistant", content="Yesterday"))
        return replace(
            example(),
            position=i,
            kind=kind,
            task="locomo",
            messages=messages,
            feedback=1 if kind == "qa" else None,
        )

    saved = []
    with closing(AWM(None, "local", tmp_path)) as bank:
        for i, kind in enumerate(["session", "qa", "qa", "session"]):
            e = event(i, kind)
            usage = MemoryUsage()
            bank.update(e, usage=usage)
            saved.append(dict(record=dict(kind=kind), **bank.checkpoint(e, usage)))
        service.assert_not_called()
    with closing(AWM(None, "local", tmp_path)) as bank:
        for item in saved:
            bank.restore(item)
        e = replace(example(), position=4)
        usage = MemoryUsage()
        bank.update(e, usage=usage)
        prompt = service.call_args.kwargs["messages"][0]["content"]
        assert "dialogue 0" in prompt and prompt.count("Yesterday") == 2
        assert "SHOW COLUMNS" in prompt and "enter_flight_locations" in prompt
        assert "Keep specific facts" in prompt and "Environment:" not in prompt
        assert bank.checkpoint(e, usage)["awm_candidate"] is None
        assert not bank.pending
        (hit,) = bank.search(MemoryQuery(6, "os-std", "date"), usage=MemoryUsage())
        assert hit.source_positions == (0, 1, 2, 3, 4)


def test_none_clears_mixed_batch_on_resume(service, tmp_path):
    service.return_value.choices[0].message.content = "NONE"
    saved = []
    with closing(AWM(None, "local", tmp_path)) as bank:
        for i in range(7):
            e = replace(example(i % 5), position=i, feedback=0 if i == 1 else 1)
            u = MemoryUsage()
            bank.update(e, usage=u)
            saved.append(bank.checkpoint(e, u))
            assert u.actual_writes == 0
    service.assert_called_once()
    assert json.loads((tmp_path / "workflows/000005.json").read_bytes())["positions"] == [
        0,
        2,
        3,
        4,
        5,
    ]
    with closing(AWM(None, "local", tmp_path)) as bank:
        for checkpoint in saved:
            bank.restore(checkpoint)
        assert [entry["position"] for entry in bank.pending] == [6]
        assert not bank.entries


def test_input_errors():
    from agentmemorybench.memories.awm.memory import ONE_SHOT

    valid = "## compare\nCompute the delta between two counts\nquery\nsubtract"
    assert parse_workflows(ONE_SHOT + "\n" + valid) == [valid]
    assert parse_workflows("NONE") == []
    for text in [
        "",
        "not a workflow",
        "## one\nDescription",
        "## one\nDescription\nstep 1\n## bad",
    ]:
        with pytest.raises(RuntimeError):
            parse_workflows(text)


def test_single_step_recovery(service, tmp_path):
    text = (Path(__file__).parent / "fixtures/awm_alfworld_single.md").read_text().strip()
    choice = service.return_value.choices[0]
    choice.message.content = text
    saved = []
    last = replace(example(4), position=170)
    with closing(AWM(None, "local", tmp_path)) as bank:
        for i, pos in enumerate((160, 161, 164, 165)):
            event = replace(example(i), position=pos)
            usage = MemoryUsage()
            bank.update(event, usage=usage)
            saved.append(bank.checkpoint(event, usage))
        choice.finish_reason = "length"
        with pytest.raises(RuntimeError, match="length"):
            bank.update(last, usage=MemoryUsage())
        assert len(bank.pending) == 4
        assert not (bank.folder / "000170.json").exists()
    choice.finish_reason = "stop"
    for _ in range(2):
        with closing(AWM(None, "local", tmp_path)) as bank:
            for item in saved:
                bank.restore(item.copy())
            usage = MemoryUsage()
            metrics = bank.update(last, usage=usage)
            assert metrics == dict(
                awm_batches_observed=1,
                awm_single_step_rejected=7,
                awm_all_single_step_batches=1,
                awm_none_batches=0,
            )
            assert not bank.pending and not bank.entries
            assert usage.actual_writes == usage.embedding_calls == 0
            assert bank.checkpoint(last, usage)["awm_candidate"] is None
    assert service.call_count == 2  # truncated, then stop; the receipt replay is free
    # Old v4 receipts have no counters. Never infer NONE from an empty list.
    path = tmp_path / "workflows/000170.json"
    old = json.loads(path.read_bytes())
    del old["metrics"]
    path.write_text(json.dumps(old))
    with closing(AWM(None, "local", tmp_path)) as bank:
        for item in saved:
            bank.restore(item.copy())
        assert bank.update(last, usage=MemoryUsage()) is None
        assert not bank.pending and service.call_count == 2

    valid = "## compare\nCompare two counts\nquery\nsubtract"
    assert parse_workflows(text + "\n" + valid, metrics=metrics) == [valid]
    assert metrics["awm_single_step_rejected"] == 7 and not metrics["awm_all_single_step_batches"]
    assert parse_workflows("NONE", metrics=metrics) == []
    assert metrics["awm_none_batches"] == 1 and not metrics["awm_single_step_rejected"]


def test_resume_after_embedding_failure(tmp_path, service, monkeypatch):
    from tokenizers import Tokenizer, models

    path = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"unk": 0}, unk_token="unk")).save(str(path))
    plan = tmp_path / "manifest.json"
    events = [
        dict(kind="session", text="private session", session=1),
        *[dict(kind="execution", task="dbbench-std", index=i) for i in range(4)],
        dict(kind="qa", question="next?", qa_id="a"),
    ]
    plan.write_text(json.dumps(dict(task="db", seed=1, history=6, events=events)))

    def execute(controller, index, directory, **kwargs):
        assert kwargs["memory"]("original request") == ""
        directory.mkdir(exist_ok=True)
        original = example(index).messages
        turns = []
        for i in range(1, len(original), 2):
            action = original[i]
            action["tool_calls"][0]["id"] = str(i)
            reply = dict(finish=False, messages=[dict(**original[i + 1], tool_call_id=str(i))])
            turns.append(dict(action=action, response=reply))
        out = directory / f"trace-{index}.json"
        out.write_text(
            json.dumps(
                dict(
                    initial=dict(messages=original[:1]),
                    turns=turns,
                    reward=1,
                    status="completed",
                    cli={},
                )
            )
        )
        return out

    execute = Mock(side_effect=execute)
    monkeypatch.setattr(event_module, "run_episode", execute)
    fail = True

    def embed(self, texts, usage):
        if fail:
            raise RuntimeError("BGE unreachable")
        usage.add_embedding(7)
        return [[1, 0]] * len(texts)

    monkeypatch.setattr(AWM, "embed", embed)
    qa = Mock(return_value=dict(result="answer", exit_code=0, is_error=False))
    monkeypatch.setattr(event_module, "run_claude", qa)
    root = tmp_path / "run"
    pause = Event()
    settings = dict(memory="awm", model="test", tokenizer=path, resume_dir=root, global_pause=pause)
    with pytest.raises(RuntimeError, match="BGE unreachable"):
        runner.run_stream(plan, tmp_path, None, **settings)
    assert pause.is_set() and (root / "workflows/000004.json").exists()
    pause.clear()
    fail = False
    runner.run_stream(plan, tmp_path, None, **settings)
    item = json.loads((root / "checkpoints/000004.done.json").read_text())
    assert item["entries"][0]["positions"] == [0, 1, 2, 3, 4]
    assert execute.call_count == 4 and service.call_count == 1
    assert "Find maxima" in qa.call_args.kwargs["memory"]
    assert "private session" in str(service.call_args)
    cost = json.loads((root / "cost.json").read_text())["total"]
    assert cost["memory_llm_tokens"] == 125 and cost["embedding_tokens"] == 14
    assert cost["actual_writes"] == 1 and cost["update_calls"] == 6
    assert cost["awm_batches_observed"] == 1 and cost["awm_none_batches"] == 0
    assert cost["search_calls"] == 5
    from agentmemorybench.memories.runtime import StreamContext
    from agentmemorybench.snapshots import snapshot_view

    ctx = StreamContext(root, [], None, "local", None, {}, tmp_path, 16384)
    query = MemoryQuery(0, "locomo", "maximum")
    with snapshot_view(ctx, 60) as search:
        assert not search(query, usage=MemoryUsage())
    with snapshot_view(ctx, 80) as search:
        assert search(query, usage=MemoryUsage())[0].source_positions == (0, 1, 2, 3, 4)
    assert service.call_count == 1
    assert siliconflow.redact("key test-memory") == "key [redacted]"


@pytest.mark.parametrize("method", ["everos", "awm"])
@pytest.mark.parametrize("status,attempts", [(401, 1), (402, 1), (429, 6)])
def test_memory_llm_global_pause(method, status, attempts, tmp_path, service, monkeypatch):
    import asyncio

    import httpx
    import openai

    from agentmemorybench.memories.everos.memory import EverOS

    failure = openai.APIStatusError(
        "provider error",
        response=httpx.Response(status, request=httpx.Request("POST", "https://example.org")),
        body=None,
    )
    event = example(4)
    if method == "awm":
        bank = AWM(None, "local", tmp_path)
        for i in range(4):
            bank.update(example(i), usage=MemoryUsage())
        service.side_effect = failure
    else:
        bank = EverOS.__new__(EverOS)
        bank.clock = [(0, [])] * 5
        bank.slots = BoundedSemaphore(1)
        bank.failure = None
        bank.loop = asyncio.Runner()
        bank._shutdown = Mock()
        bank._open = Mock(side_effect=lambda pos: setattr(bank, "failure", None))

        async def create():
            service()
            raise failure

        api = SimpleNamespace(create=create)
        bank._meter(api, llm=True)

        async def write(*args):
            # A background task can consume an SDK failure.
            await asyncio.gather(api.create(), return_exceptions=True)

        bank._write = write
    pause = Event()
    monkeypatch.setattr(pause, "wait", lambda seconds: False)
    expected = siliconflow.AccountPaused if status != 429 else openai.APIStatusError
    with pytest.raises(expected):
        run_stage(
            "execution write",
            bank.update,
            event,
            usage=MemoryUsage(),
            position=4,
            total_events=5,
            progress=None,
            retries=5,
            global_pause=pause,
            finish_current=True,
        )
    assert pause.is_set() and service.call_count == attempts
    if method == "everos":
        bank.loop.close()
    else:
        assert len(bank.pending) == 4
        bank.close()
