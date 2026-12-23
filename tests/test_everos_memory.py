"""B4 protocol and error propagation tests. No third-party service calls."""

import asyncio
import json
from threading import BoundedSemaphore
from types import SimpleNamespace

import pytest

from agentmemorybench.memories.base import MemoryQuery, MemoryUsage
from agentmemorybench.memories.everos.memory import EverOS, timeline, candidates
from agentmemorybench.memories import retrieval


@pytest.mark.parametrize("action", ["add", "update"])
def test_profile_update_host_date(capsys, action):
    pytest.importorskip("everos")
    from unittest.mock import AsyncMock
    from everalgo.user_memory.profile._replies import _UpdateOutput
    from everos.component.llm.openai_provider import OpenAIProvider, _AttemptFailedError
    from agentmemorybench.memories.everos.memory import install_profile_repair

    profile = OpenAIProvider(model="test", api_key="stub")
    install_profile_repair(profile)
    msg = SimpleNamespace(refusal=None, content="")
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    profile._send = AsyncMock(
        return_value=SimpleNamespace(model="test", choices=[choice], usage=None)
    )
    data = dict(category="hobby", evidence="quote", description="fact")
    ops = [dict(action=action, type="explicit_info", data=data) for _ in range(5)]
    if action == "update":
        for i, op in enumerate(ops):
            op["index"] = i
    valid = json.dumps(dict(operations=ops))

    async def check():
        msg.content = valid
        assert await profile._attempt({}, _UpdateOutput, 1) == valid
        data["observed_at"] = 123
        msg.content = json.dumps(dict(operations=ops))
        assert json.loads(await profile._attempt({}, _UpdateOutput, 1)) == json.loads(valid)
        assert profile._send.await_count == 2
        choice.finish_reason = "length"
        with pytest.raises(_AttemptFailedError, match="cut short"):
            await profile._attempt({}, _UpdateOutput, 1)
        choice.finish_reason = "stop"
        del data["category"]
        msg.content = json.dumps(dict(operations=ops))
        with pytest.raises(_AttemptFailedError, match="validation"):
            await profile._attempt({}, _UpdateOutput, 1)
        await profile._client.close()

    asyncio.run(check())
    assert capsys.readouterr().out.count("removed 5 observed_at fields") == 1


def test_atomic_recovery_across_provider_restore():
    pytest.importorskip("everos")
    import httpx
    from openai import APITimeoutError
    from unittest.mock import AsyncMock
    from everalgo.user_memory._replies import _AtomicFactsReply
    from everalgo.user_memory.episode._replies import _SummaryReply
    from everos.component.llm.openai_provider import OpenAIProvider, LLMCallError
    from agentmemorybench.memories.everos.memory import ATOMIC_FIELDS

    bank = EverOS.__new__(EverOS)
    bank.slots = BoundedSemaphore(2)
    bank.usage = MemoryUsage()
    bank.atomic_retry = False
    bank.atomic_metrics = dict.fromkeys(ATOMIC_FIELDS, 0)
    body = {"chat_template_kwargs": {"enable_thinking": False}}
    req = dict(messages=[], extra_body=body)
    raw = '{"atomic_facts":{"atomic_fact":["one"]}}'

    def reply(content, reason="stop"):
        choice = SimpleNamespace(
            message=SimpleNamespace(content=content, refusal=None), finish_reason=reason
        )
        usage = SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18)
        return SimpleNamespace(model="test", choices=[choice], usage=usage)

    def open_provider(*responses):
        bank.failure = None
        p = OpenAIProvider(model="test", api_key="stub")
        api = p._client.chat.completions
        api.create = send = AsyncMock(side_effect=responses)
        bank._install_atomic_recovery(p)
        bank._meter(api, llm=True)
        return p, send

    async def run():
        timeout = APITimeoutError(request=httpx.Request("POST", "http://localhost"))
        p, send = open_provider(timeout)
        for _ in range(3):
            with pytest.raises(LLMCallError):
                await p._request_valid_reply(req, _AtomicFactsReply)
        send.assert_awaited_once_with(**req)
        assert bank.atomic_metrics["everos_atomic_timeout_count"] == 1
        await p._client.close()

        p, send = open_provider(
            reply('{"summary":"ok"}'),
            reply(raw),
            reply(raw),
            reply("x" * 800, "length"),
            reply(raw),
            reply("{}"),
            reply(raw),
        )
        await p._request_valid_reply(req, _SummaryReply)
        for _ in range(4):
            assert await p._request_valid_reply(req, _AtomicFactsReply) == raw
        calls = [c.kwargs for c in send.await_args_list]
        for i, call in enumerate(calls):
            if i in (1, 4):
                assert call == dict(req, extra_body=dict(body, repetition_penalty=1.05))
            else:
                assert call == req
        assert len(calls) == 7 and bank.usage.llm_calls == 7
        assert "repetition_penalty" not in body
        assert bank.atomic_metrics["everos_atomic_fallback_calls"] == 2
        assert bank.atomic_metrics["everos_atomic_fallback_tokens"] == 36
        await p._client.close()

    asyncio.run(run())


def test_timeout_after_restore_hides_query():
    import httpx
    from openai import APITimeoutError
    from unittest.mock import Mock

    bank = EverOS.__new__(EverOS)
    bank.clock = [(0, [])]
    req = httpx.Request(
        "POST",
        "https://api.siliconflow.cn/v1/chat/completions?private=hidden",
        extensions={"timeout": {"read": 240}},
    )
    bank.failure = APITimeoutError(request=req)
    bank._write = Mock(side_effect=RuntimeError("provider error"))
    bank.loop = Mock()
    bank._shutdown, bank._open = Mock(), Mock()
    with pytest.raises(RuntimeError, match="api.siliconflow.cn/v1/chat/completions .*240s") as err:
        bank.update(SimpleNamespace(position=0, kind="session"), usage=MemoryUsage())
    assert "hidden" not in str(err.value)
    bank._open.assert_called_once_with(0)


def test_profile_only_override(monkeypatch):
    from agentmemorybench.memories.everos.memory import configure_llms, PROFILE_MODEL
    from agentmemorybench import siliconflow

    monkeypatch.delenv("EVEROS_PROFILE_VLLM_API_KEY", raising=False)
    profile = SimpleNamespace(timeout_seconds=240)
    settings = SimpleNamespace(
        llm=SimpleNamespace(profile=profile, model="Qwen/Qwen3-14B", base_url=siliconflow.BASE_URL)
    )
    configure_llms(settings, "cloud-key")
    assert settings.llm.api_key.get_secret_value() == "cloud-key"
    assert settings.llm.base_url == siliconflow.BASE_URL and settings.llm.model == "Qwen/Qwen3-14B"
    assert profile.api_key.get_secret_value() == "local"
    assert profile.model == PROFILE_MODEL and profile.base_url == siliconflow.LOCAL_URL
    assert profile.extra["extra_body"]["chat_template_kwargs"]["enable_thinking"] is False
    assert profile.timeout_seconds == 240


def test_clock():
    conversation = dict(
        sessions=[
            dict(
                session_index=1,
                date_time="3:47 pm on 17 March, 2022",
                messages=[dict(speaker="John", text="Hello"), dict(speaker="James", text="Hi")],
            )
        ]
    )
    events = [
        dict(kind="session", session=1, text="3:47 pm on 17 March, 2022\nJohn: Hello\nJames: Hi"),
        dict(kind="execution"),
        dict(kind="qa"),
    ]
    clock = timeline(conversation, events)
    assert [t for t, _ in clock] == [1647532020000, 1647532021000, 1647532022000]
    assert [m["sender_id"] for m in clock[0][1]] == ["john", "james"]
    assert clock[0][1][1]["timestamp"] == 1647532020001
    events[0]["text"] = "changed"
    with pytest.raises(ValueError, match="frozen"):
        timeline(conversation, events)


def test_global_rank_with_duplicate_episodes(monkeypatch):
    bank = EverOS.__new__(EverOS)
    bank.owners = ["james", "john", "observer"]
    bank.reranker = None
    calls = []

    async def call(endpoint, **kw):
        assert endpoint == "search" and kw["top_k"] == 10 and kw["include_profile"]
        who = kw["user_id"]
        calls.append(who)
        start = 10 if who == "observer" else 0
        return dict(
            episodes=[
                dict(
                    session_id=f"event-{i}", episode=f"memory {i}", timestamp="2022-03-17T10:00:00Z"
                )
                for i in range(start, start + 10)
            ],
            profiles=[
                dict(profile_data=dict(summary="(no summary)" if who == "observer" else who))
            ],
        )

    bank._call = call

    def rank(client, query, docs, usage):
        assert len(docs) == 20
        return [(i, i / 20) for i in reversed(range(20))]

    monkeypatch.setattr(retrieval, "rerank", rank)
    with asyncio.Runner() as bank_loop:
        bank.loop = bank_loop
        results = bank.search(MemoryQuery(20, "locomo", "test"), usage=MemoryUsage())
    assert calls == bank.owners
    assert len(results) == 12
    assert results[0].content.startswith("[Profile: james]")
    assert [r.source_positions[0] for r in results[2:]] == list(range(19, 9, -1))


def test_same_text_across_sessions_is_retained():
    hits = dict(episodes=[dict(session_id=str(i), episode="hello") for i in range(2)])
    assert len(candidates(["a", "b"], [hits, hits])[1]) == 2


def test_serial_llm_limit_and_failure():
    bank = EverOS.__new__(EverOS)
    bank.slots = BoundedSemaphore(1)
    bank.failure = None
    bank.usage = MemoryUsage()
    active = peak = calls = 0

    async def create(**kw):
        nonlocal active, peak, calls
        calls += 1
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.005)
        active -= 1
        if kw.get("fail"):
            raise RuntimeError("429")
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=5, completion_tokens=1))

    api = SimpleNamespace(create=create)
    bank._meter(api, llm=True)

    async def run():
        await asyncio.gather(api.create(), api.create())
        failures = await asyncio.gather(api.create(fail=True), api.create(), return_exceptions=True)
        assert all("429" in str(e) for e in failures)

    asyncio.run(run())
    assert peak == 1 and calls == 3 and bank.usage.llm_calls == 2
    assert bank.slots.acquire(False)
