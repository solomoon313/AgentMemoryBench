from types import SimpleNamespace
import pytest
from agentmemorybench.environments.native_session import NativeSession


def test_messages_and_cancel():
    cleaned = []

    async def run(session):
        try:
            session.inject(dict(role="user", content="task"))
            first = await session.action()
            session.inject(dict(role="tool", content=first.messages[0]["content"]))
            session.inject(SimpleNamespace(reward=0))
            await session.action()
            session.inject(SimpleNamespace(reward=1))
            return SimpleNamespace(status="completed")
        finally:
            cleaned.append(True)

    for finish in (True, False):
        ep = NativeSession(run, [])
        assert ep.initial["messages"][0]["content"] == "task"
        step = ep.interact(dict(content="ok"))
        assert not step["finish"] and step["messages"][0]["content"] == "ok"
        if finish:
            assert ep.interact({})["reward"] == 1
            with pytest.raises(RuntimeError):
                ep.interact({})
        ep.close()
    assert len(cleaned) == 2


def test_infrastructure_error_not_zero():
    async def bad(session):
        session.inject(SimpleNamespace(reward=0))
        return SimpleNamespace(status="task error")

    with pytest.raises(RuntimeError, match="Unscored"):
        NativeSession(bad, [])
