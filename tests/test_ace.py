"""Run upstream ACE on scripted provider responses. No network access."""

import json
from contextlib import closing
from dataclasses import replace
from threading import BoundedSemaphore
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agentmemorybench import runner, siliconflow
from agentmemorybench.execution import event as event_module
from agentmemorybench.memories.ace.memory import ACE, MODEL
from agentmemorybench.memories.base import MemoryEvent, MemoryQuery, MemoryUsage
from agentmemorybench.memories.registry import settings_for


def test_no_embedding(tmp_path):
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text("{}")
    config = settings_for("ace", tokenizer, 16384, "local")
    assert "retrieval" not in config
    assert config["ace"]["memory_tokens"] == 16384
    assert config["ace"]["ground_truth"] is False


@pytest.fixture
def adapter(tmp_path, monkeypatch):
    pytest.importorskip("amb_ace")
    import openai

    slots = BoundedSemaphore(1)
    calls = []
    responses = []

    def create(**kw):
        assert not slots.acquire(False)
        assert kw["model"] == MODEL and kw["temperature"] == 0
        assert kw["response_format"] == {"type": "json_object"}
        assert kw["extra_body"] == {"enable_thinking": False}
        calls.append(kw["messages"][0]["content"])
        data = responses.pop(0)
        if isinstance(data, Exception):
            raise data
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)))],
            usage=SimpleNamespace(prompt_tokens=13, completion_tokens=4),
        )

    monkeypatch.setenv("ACE_SILICONFLOW_API_KEY", "test-memory")
    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kw: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=lambda: None
        ),
    )
    ctx = SimpleNamespace(
        run=tmp_path, slots=slots, plan=dict(events=[1, 2, 3]), memory_tokens=16384, completed=[]
    )
    return ctx, calls, responses


REFLECT = dict(key_insight="Test insight", bullet_tags=[])
ADD = dict(
    reasoning="Supported",
    operations=[dict(type="ADD", section="others", content="Remember Orchard")],
)
NOOP = dict(reasoning="Nothing new", operations=[])


@pytest.mark.parametrize(
    "role,finish,broken",
    [
        (role, finish, broken)
        for role in ("reflect", "curate")
        for finish, broken in [
            ("length", '{"a":'),
            ("length", '{"a":' + " " * 4085),
            ("stop", '{"a":1' + " \n" * 160),
        ]
    ]
    + [
        ("reflect", "stop", {"reasoning": "Only a short explanation"}),
        ("reflect", "stop", {"bullet_tags": {}}),
        ("reflect", "stop", {"bullet_tags": None}),
    ],
)
@pytest.mark.parametrize("failures", [1, 2, 3])
def test_vllm_recovery_is_per_call(adapter, monkeypatch, role, finish, broken, failures):
    import openai
    from agentmemorybench.execution.retry import run_stage
    from agentmemorybench.services import MEMORY

    ctx, _, _ = adapter
    monkeypatch.setitem(MEMORY, "provider", "vllm")
    monkeypatch.setenv("AMB_MEMORY_API_KEY", "stub")
    monkeypatch.setattr("agentmemorybench.execution.retry.time.sleep", lambda _: None)
    requests = []
    outputs = [REFLECT, NOOP, REFLECT, ADD]
    index = int(role == "curate")
    outputs[index:index] = [broken] * failures

    def create(**kw):
        requests.append(kw)
        value = outputs.pop(0)
        content = value if isinstance(value, str) else json.dumps(value)
        choice = SimpleNamespace(
            message=SimpleNamespace(content=content),
            finish_reason=finish if value == broken else "stop",
        )
        return SimpleNamespace(
            choices=[choice], usage=SimpleNamespace(prompt_tokens=13, completion_tokens=4)
        )

    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kw: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=lambda: None
        ),
    )
    event = MemoryEvent(
        0,
        "locomo",
        "qa",
        [dict(role="user", content="Where?"), dict(role="assistant", content="Orchard")],
        0,
    )
    with closing(ACE(ctx)) as bank:
        if failures == 3 and role == "reflect":
            shown = "## OTHERS\n[misc-00001] helpful=0 harmful=0 :: VISIBLE\n"
            bank.state["text"] = shown + "[misc-00002] helpful=0 harmful=0 :: HIDDEN"
            bank.state["next_id"] = 3
            event = replace(event, injected_chars=len(shown))
        usage = MemoryUsage()
        metrics = run_stage(
            "qa write",
            bank.update,
            event,
            usage=usage,
            position=0,
            total_events=3,
            progress=None,
            retries=failures,
            global_pause=None,
        )
        assert usage.llm_calls == 2 + failures and usage.actual_writes == 0
        assert metrics == {"ace_fallback_calls": failures, "ace_fallback_tokens": 17 * failures}
        assert bank.update(event, usage=MemoryUsage()) == metrics
        clean = bank.update(replace(event, position=1), usage=MemoryUsage())
        assert clean == {"ace_fallback_calls": 0, "ace_fallback_tokens": 0}
    assert requests[index]["messages"] == requests[index + 1]["messages"]
    assert len(requests) == 4 + failures
    for i, req in enumerate(requests):
        expected = {"chat_template_kwargs": {"enable_thinking": False}}
        if index < i <= index + failures:
            escalate = i >= index + 2 and role == "reflect"
            expected["repetition_penalty"] = 1.10 if escalate else 1.05
        reminder = i == 3 and failures == 3 and role == "reflect"
        prompt = req["messages"][-1]["content"]
        assert ("Visible IDs:" in prompt) == reminder
        if reminder:
            assert 'Visible IDs: ["misc-00001"]' in prompt and "misc-00002" not in prompt
        assert req["response_format"] == {"type": "json_object"}
        assert req["extra_body"] == expected
        assert req["max_tokens"] == 4096


def test_same_pipeline(adapter):
    ctx, calls, responses = adapter
    events = [
        MemoryEvent(0, "locomo", "session", [dict(role="user", content="James likes Orchard")]),
        MemoryEvent(
            1,
            "locomo",
            "qa",
            [dict(role="user", content="Which?"), dict(role="assistant", content="Orchard")],
            1,
        ),
        MemoryEvent(
            2,
            "os-std",
            "execution",
            [dict(role="user", content="inspect"), dict(role="tool", content="permission denied")],
            0,
        ),
    ]
    with closing(ACE(ctx)) as bank:
        assert not bank.search(MemoryQuery(0, "locomo", "x"), usage=MemoryUsage())
        for i, e in enumerate(events):
            tag = "helpful" if i == 1 else "harmful"
            responses.extend(
                [
                    REFLECT if not i else dict(bullet_tags=[dict(id="misc-00001", tag=tag)]),
                    NOOP if i else ADD,
                ]
            )
            usage = MemoryUsage()
            if e.kind != "session":
                e = replace(e, injected_chars=len(bank.state["text"]))
            bank.update(e, usage=usage)
            assert (
                usage.llm_calls == 2
                and usage.llm_input_tokens == 26
                and usage.llm_output_tokens == 8
            )
            assert usage.actual_writes == int(i == 0)
            assert "expert analyst" in calls[-2] and "master curator" in calls[-1]
            assert "Ground Truth" not in calls[-2]
        assert "Not provided" in calls[0] and "Observed conversation session." in calls[0]
        assert calls[0].count("James likes Orchard") == 1
        assert "James likes Orchard" in calls[1]
        assert "Reward: 1" in calls[2] and "Reward: 0" in calls[4]
        assert "permission denied" in calls[4]
        q = MemoryQuery(3, "kg-std", "query")
        hits = bank.search(q, usage=MemoryUsage())
        assert "helpful=1 harmful=1" in hits[0].content
    ctx.completed = events
    with closing(ACE(ctx)) as bank:
        assert bank.search(q, usage=MemoryUsage()) == hits
    assert len(calls) == 6


def test_resume_curator(adapter, monkeypatch):
    from tokenizers import Tokenizer, models

    ctx, calls, responses = adapter
    path = ctx.run / "tok.json"
    Tokenizer(models.WordLevel({"unk": 0}, unk_token="unk")).save(str(path))
    plan = ctx.run / "plan.json"
    plan.write_text(
        json.dumps(
            dict(
                task="db",
                history=6,
                seed=1,
                events=[
                    dict(kind="session", session=1, text="Test"),
                    dict(kind="qa", qa_id="a", question="Where?"),
                ],
            )
        )
    )
    root = ctx.run / "stream"
    opts = dict(memory="ace", tokenizer=path, model="test", resume_dir=root, memory_slots=ctx.slots)
    answer = Mock(return_value=dict(result="candidate", is_error=False, exit_code=0))
    monkeypatch.setattr(event_module, "run_claude", answer)
    responses.extend([REFLECT, ADD, REFLECT, RuntimeError("offline")])
    with pytest.raises(RuntimeError, match="offline"):
        runner.run_stream(plan, ctx.run, None, **opts)
    assert "Orchard" in answer.call_args.kwargs["memory"]
    responses.append(NOOP)
    runner.run_stream(plan, ctx.run, None, **opts)
    assert len(calls) == 5 and answer.call_count == 1
    audit = json.loads((root / "playbook/000001.reflection.json").read_text())
    assert audit["visible_ids"] == ["misc-00001"]
    assert calls[3] == calls[4]
    cost = json.loads((root / "cost.json").read_text())["total"]
    assert cost["memory_llm_calls"] == 4 and cost["embedding_calls"] == 0
    assert cost["memory_llm_tokens"] == 68 and cost["actual_writes"] == 1
    from agentmemorybench.memories.runtime import StreamContext
    from agentmemorybench.snapshots import snapshot_view

    view = StreamContext(root, [], None, "local", ctx.slots, {}, ctx.run, 16384)
    with snapshot_view(view, 100) as search:
        hits = search(MemoryQuery(0, "locomo", "Where?"), usage=MemoryUsage())
        assert "Orchard" in hits[0].content
    assert len(calls) == 5


def test_auth(adapter):
    import httpx
    import openai

    ctx, calls, responses = adapter
    responses.append(
        openai.AuthenticationError(
            "bad",
            response=httpx.Response(401, request=httpx.Request("POST", "https://example.org")),
            body=None,
        )
    )
    with closing(ACE(ctx)) as bank, pytest.raises(siliconflow.AccountPaused):
        bank.update(
            MemoryEvent(0, "locomo", "session", [dict(role="user", content="hello")]),
            usage=MemoryUsage(),
        )
    assert len(calls) == 1 and ctx.slots.acquire(False)


@pytest.mark.parametrize("kind", ["session", "qa", "execution"])
def test_only_fully_injected_bullets_can_receive_credit(adapter, kind):
    from tokenizers import Tokenizer, models, pre_tokenizers

    from agentmemorybench.memories.budget import pack_memory

    ctx, calls, responses = adapter
    tokenizer = Tokenizer(models.WordLevel({"unk": 0}, unk_token="unk"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    book = (
        "## OTHERS\n"
        "[misc-00001] helpful=0 harmful=0 :: VISIBLE\n"
        "[misc-00002] helpful=0 harmful=0 :: PARTIAL\n"
        + "example " * 16500
        + "\n[misc-00003] helpful=0 harmful=0 :: HIDDEN"
    )
    with closing(ACE(ctx)) as bank:
        bank.state = dict(text=book, next_id=4, positions=[0])
        record = {}
        if kind != "session":
            items = bank.search(MemoryQuery(1, "locomo", "question"), usage=MemoryUsage())
            prompt = pack_memory(items, tokenizer, 16384, record)
            assert "PARTIAL" in prompt and "HIDDEN" not in prompt
            assert len(prompt) == record["injected_chars"]
        event = MemoryEvent(
            1,
            "locomo" if kind != "execution" else "os-std",
            kind,
            [dict(role="user", content="question")],
            injected_chars=record.get("injected_chars", 0),
        )
        tags = [
            dict(id="misc-00001", tag="helpful"),
            dict(id="misc-00002", tag="harmful"),
            dict(bullet="misc-00003", tag="helpful"),
            dict(id="invented", tag="harmful"),
        ]
        responses.extend([dict(bullet_tags=tags), NOOP])
        bank.update(event, usage=MemoryUsage())
        assert len(calls) == 2
        assert ("VISIBLE" in calls[0]) == (kind != "session")
        assert "PARTIAL" not in calls[0] and "HIDDEN" not in calls[0]
        assert "HIDDEN" in calls[1] and "invented" not in calls[1]
        audit = json.loads((ctx.run / "playbook/000001.reflection.json").read_text())
        assert audit["tags"] == ([] if kind == "session" else tags[:1])
        assert audit["visible_ids"] == ([] if kind == "session" else ["misc-00001"])
        assert bank.state["text"] == (
            book if kind == "session" else book.replace("helpful=0", "helpful=1", 1)
        )
