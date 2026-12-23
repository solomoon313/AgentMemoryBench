"""Exercise the pinned ReMe engine offline. Only the OpenAI transport is stubbed."""

from contextlib import closing
import json
from threading import BoundedSemaphore
from zipfile import ZipFile

import pytest

from agentmemorybench import siliconflow
from agentmemorybench.memories.base import MemoryUsage, MemoryEvent, MemoryQuery
from agentmemorybench.memories.reme.memory import ReMe, messages_for, MODEL


def test_tool_observation():
    native = pytest.importorskip("reme.steps.evolve.auto_memory").AutoMemoryStep
    result = dict(type="tool_result", id="c1", name="execute_sql", output="OBS-678")
    raw = dict(role="assistant", name="agent", content=[result])
    event = MemoryEvent(
        1,
        "dbbench-std",
        "execution",
        [
            dict(role="user", content="list tables"),
            dict(
                role="assistant",
                tool_calls=[dict(function=dict(name="execute_sql", arguments="{}"))],
            ),
            dict(role="tool", content=result["output"]),
        ],
        0,
    )
    text = messages_for(event, (1647532021000, []))[0]
    assert "OBS-678" not in native._format_history(None, [native._to_msg(raw)])
    rendered = native._format_history(None, [native._to_msg(text)])
    assert all(
        s in rendered for s in ("execute_sql", "OBS-678", "feedback=0", "2022-03-17T15:47:01")
    )


def test_empty_reply_is_not_an_intentional_skip():
    from types import SimpleNamespace
    from agentmemorybench.memories.reme.memory import validate_reply

    msg = SimpleNamespace(content="", tool_calls=[], model_extra={"reasoning_content": "private"})
    response = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=msg)],
        usage=SimpleNamespace(completion_tokens=56),
    )
    with pytest.raises(RuntimeError, match="output_tokens=56") as caught:
        validate_reply(response)
    assert "private" not in str(caught.value)
    msg.content = "Skip this greeting"
    validate_reply(response)
    msg.content = None
    msg.tool_calls = [object()]
    validate_reply(response)


@pytest.mark.parametrize("job,finish,tools,text,repair", [
    ("auto_dream", "stop", [], '{"units":[{"name":"game"}]', True),
    ("auto_dream", "stop", [], '{"units":[]}', False),
    ("auto_dream", "stop", [], '{"units":[bad]', False),
    ("auto_dream", "stop", [], '{"other":[]', False),
    ("auto_dream", "stop", [], '{"units":[],"other":[]', False),
    ("auto_dream", "length", [], '{"units":[]', False),
    ("auto_dream", "stop", [1], '{"units":[]', False),
    ("auto_memory", "stop", [], '{"units":[]', False),
])
def test_dream_missing_brace(job, finish, tools, text, repair):
    from types import SimpleNamespace
    from agentmemorybench.memories.reme.memory import validate_reply

    msg = SimpleNamespace(content=text, tool_calls=tools)
    choice = SimpleNamespace(finish_reason=finish, message=msg)
    validate_reply(SimpleNamespace(choices=[choice]), job)
    assert msg.content == text + ("}" if repair else "")


def test_phase_costs_and_reports(tmp_path, monkeypatch):
    import csv
    from collections import Counter
    from agentmemorybench import status
    from agentmemorybench.evaluation.efficiency import summarize
    from agentmemorybench.evaluation.report import report
    from agentmemorybench.execution.event import Event

    bank = ReMe.__new__(ReMe)
    bank.clock = [(1647532021000, [])] * 2
    bank.boundaries = {1}
    bank._last_update = None
    bank._snapshot = lambda _: None
    bank._shutdown = lambda: None
    bank._open = lambda _: None
    first = True

    def job(name, **kwargs):
        nonlocal first
        if name == "auto_memory":
            bank.usage.add_llm(8, 2)
            if first:
                first = False
                raise RuntimeError("retry")
            return dict(created=False, modified=True)
        if name == "auto_dream":
            bank.usage.add_llm(12, 3)
            return dict(dream=dict(nodes_created=["a"], nodes_updated=["b"]))
        assert name == "sync"
        bank.usage.add_embedding(4)

    bank._job = job

    def stage(label, op, obs, usage, **kwargs):
        try:
            return op(obs, usage=usage)
        except RuntimeError:
            return op(obs, usage=usage)

    run = tmp_path / "runs/reme/demo"
    run.mkdir(parents=True)
    rows = []
    live = Counter()
    for i, kind in enumerate(("qa", "execution")):
        e = Event(i, dict(kind=kind), run, stage)
        e.native = False
        e.messages = [dict(role="user", content="example")]
        e.record["reward"] = 1
        e.commit(bank, e.started)
        record = json.loads((run / f"{i:06d}.done.json").read_bytes())["record"]
        rows.append(record)
        status.count_event(live, record)
    assert rows[0]["cost"]["auto_dream_tokens"] == 0
    assert rows[0]["cost"]["auto_dream_elapsed_s"] == 0
    data = summarize(rows)
    data.update(qa_correct=1, execution_successes=1, wall_elapsed_s=1)
    (run / "cost.json").write_text(json.dumps(data))
    report(tmp_path, ["reme/demo"])
    with (tmp_path / "summary.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["auto_memory_calls"] == row["auto_memory_runs"] == "3"
    assert row["auto_memory_tokens"] == "30" and row["auto_dream_tokens"] == "15"
    assert row["memory_llm_tokens"] == "45" and row["embedding_tokens"] == "8"
    assert row["daily_created"] == "0" and row["daily_updated"] == "2"
    assert row["digest_created"] == row["digest_updated"] == "1"
    assert row["writes"] == "4"
    restored = Counter()
    status.add_counts(restored, data["total"], 1, 1, 1, 1)
    for stats in (live, restored):
        text = "\n".join(status.pooled_metrics({"reme": stats}))
        assert "AutoDream (digest) | 1 | 1 | 15 |" in text


def test_real_workspace(tmp_path, monkeypatch):
    pytest.importorskip("reme")
    import openai
    import httpx

    monkeypatch.setenv(siliconflow.REME_KEY, "test-only")
    calls = []
    slots = BoundedSemaphore(1)
    reject = False
    source = "daily/2022-03-17/greeting.md"
    target = "digest/personal/greeting.md"

    async def request(self, cast_to, options, **kwargs):
        d = options.json_data
        if "embedding" in options.url:
            assert d["model"] == "BAAI/bge-m3" and d["encoding_format"] == "float"
            return cast_to.model_validate(
                dict(
                    object="list",
                    model=d["model"],
                    data=[
                        dict(embedding=[0.01] * 1024, index=i, object="embedding")
                        for i in range(len(d["input"]))
                    ],
                    usage=dict(prompt_tokens=9, total_tokens=9),
                )
            )
        assert not slots.acquire(False)
        assert str(self.base_url).rstrip("/") == siliconflow.LOCAL_URL
        assert d["model"] == MODEL
        assert options.extra_json["chat_template_kwargs"]["enable_thinking"] is False
        if reject:
            raise openai.AuthenticationError(
                "invalid",
                response=httpx.Response(401, request=httpx.Request("POST", "https://example.org")),
                body=None,
            )
        tools = [t["function"]["name"] for t in d.get("tools", [])]
        assert "<current-time>" not in str(d["messages"])
        if tools == ["daily_write"]:
            assert "2022-03-17" in str(d["messages"])
        calls.append(tools)
        message = dict(role="assistant", content='{"units":[]}')
        initial = not any(m["role"] == "tool" for m in d["messages"])
        if tools == ["read"]:
            unit = dict(
                name="greeting", bucket="personal", summary="James greets people", paths=[source]
            )
            message["content"] = json.dumps({"units": [unit]})
        if "write" in tools:
            message["content"] = json.dumps(dict(action="CREATE", target_path=target))
        if initial and (tools == ["daily_write"] or "write" in tools):
            args = dict(
                date="2022-03-17",
                session_id="event-0",
                name="greeting",
                description="hello",
                content="James says hello",
            )
            tool = "daily_write"
            if "write" in tools:
                tool = "write"
                args = dict(
                    path=target,
                    name="greeting",
                    description="salutations",
                    content=f"James uses casual greetings. [[{source}]]",
                )
            message = dict(
                role="assistant",
                content=None,
                tool_calls=[
                    dict(
                        id="call_1",
                        type="function",
                        function=dict(name=tool, arguments=json.dumps(args)),
                    )
                ],
            )
        return cast_to.model_validate(
            dict(
                id="chatcmpl-test",
                object="chat.completion",
                created=1,
                model=MODEL,
                choices=[
                    dict(
                        index=0,
                        finish_reason="tool_calls" if message.get("tool_calls") else "stop",
                        message=message,
                    )
                ],
                usage=dict(prompt_tokens=3, completion_tokens=1, total_tokens=4),
            )
        )

    monkeypatch.setattr(openai.AsyncOpenAI, "request", request)
    conversation = dict(
        sessions=[
            dict(
                session_index=1,
                date_time="3:47 pm on 17 March, 2022",
                messages=[dict(speaker="James", text="Hello world")],
            )
        ]
    )
    events = [dict(kind="session", session=1, text="3:47 pm on 17 March, 2022\nJames: Hello world")]
    query = MemoryQuery(1, "locomo", "hello")
    with closing(ReMe(tmp_path, 0, slots, conversation, events)) as bank:
        u = MemoryUsage()
        metrics = bank.update(MemoryEvent(0, "locomo", "session", [], None), usage=u)
        assert metrics["auto_memory_runs"] == metrics["auto_dream_runs"] == 1
        assert metrics["daily_created"] == metrics["digest_created"] == 1
        assert metrics["daily_updated"] == metrics["digest_updated"] == 0
        assert metrics["auto_memory_calls"] + metrics["auto_dream_calls"] == u.llm_calls
        assert (
            metrics["auto_memory_tokens"] + metrics["auto_dream_tokens"]
            == u.llm_input_tokens + u.llm_output_tokens
        )
        assert metrics["auto_memory_elapsed_s"] > 0 and metrics["auto_dream_elapsed_s"] > 0
        assert u.llm_calls == len(calls) and u.embedding_calls and u.actual_writes == 2
        assert ["read"] in calls
        hits = bank.search(query, usage=MemoryUsage())
        assert any("James says hello" in h.content for h in hits)
        assert any("James uses casual greetings" in h.content for h in hits)
    with ZipFile(tmp_path / "memory/slot-1.zip") as z:
        assert all(b"test-only" not in z.read(n) for n in z.namelist())
    with closing(ReMe(tmp_path, 1, slots, conversation, events)) as bank:
        assert bank.search(query, usage=MemoryUsage()) == hits
        assert not bank._job("auto_dream", date="2022-03-17")["dream"]["changed_paths"]
        bank.clock.append((1647532021000, []))
        reject = True
        with pytest.raises(siliconflow.AccountPaused):
            bank.update(
                MemoryEvent(1, "locomo", "qa", [dict(role="user", content="Hi")], 0),
                usage=MemoryUsage(),
            )
        assert bank.search(query, usage=MemoryUsage()) == hits
    reject = False
    from agentmemorybench.snapshots import Snapshots, snapshot_view
    from agentmemorybench.memories.runtime import StreamContext

    plan = dict(
        memory="reme", model=MODEL, task="db", seed=1, history=6, events=[*events, dict(kind="qa")]
    )
    (tmp_path / "manifest.json").write_text(json.dumps(plan))
    (tmp_path / "conversations.jsonl").write_text(
        json.dumps(dict(conversation, conversation_idx=6))
    )
    with closing(ReMe(tmp_path, 1, slots, conversation, plan["events"])) as bank:
        bank.update(
            MemoryEvent(1, "locomo", "qa", [dict(role="user", content="Hi")], 0),
            usage=MemoryUsage(),
        )
        hits = bank.search(query, usage=MemoryUsage())
    Snapshots(tmp_path).record(dict(record=dict(position=1)))
    ctx = StreamContext(tmp_path, [], None, "local", slots, {}, tmp_path, 16384)
    with snapshot_view(ctx, 100) as search:
        assert search(query, usage=MemoryUsage()) == hits
