"""Check the EverOS Cloud probe without network or credentials."""

import pytest

from scripts import check_everos


@pytest.mark.parametrize("leak", [False, True])
def test_personal_memory_boundaries(monkeypatch, leak):
    projects = {}
    calls = []

    def reply(key, endpoint, data):
        scope = data["project_id"]
        calls.append(endpoint)
        if endpoint == "add":
            assert not data["async_mode"]
            projects[scope] = data
            return {"status": "accumulated"}
        if endpoint == "flush":
            assert data["session_id"] == projects[scope]["session_id"]
            return {"status": "extracted"}
        assert endpoint == "search" and len(projects) == 2
        assert data["user_id"] == projects[scope]["messages"][0]["sender_id"]
        assert "agent_id" not in data and "filters" not in data
        if calls.count("search") <= 2:
            return {"episodes": []}
        hit = projects[scope]["messages"][0]["content"]
        return {"episodes": [{"episode": hit}], "profiles": [{"value": "Maple"}] if leak else []}

    monkeypatch.setattr(check_everos, "post", reply)
    monkeypatch.setattr(check_everos.time, "sleep", lambda _: None)
    if leak:
        with pytest.raises(RuntimeError, match="Other project"):
            check_everos.probe("mock")
    else:
        check_everos.probe("mock")
    assert calls == ["add", "flush"] * 2 + ["search"] * 4
    assert len({p["messages"][0]["sender_id"] for p in projects.values()}) == 1
