"""Check the EverOS Cloud probe without network or credentials."""

import pytest

from scripts import check_everos, compare_everos


def test_everos_named_turns():
    source = dict(
        speaker_b="John",
        sessions=[
            dict(
                date_time="3:47 pm on 17 March, 2022",
                messages=[dict(speaker="John", text="Hi"), dict(speaker="James", text="Hello")],
            )
        ],
    )
    c = compare_everos.session_messages(source, "C")
    d = compare_everos.session_messages(source, "D")
    assert c[0]["role"] == c[0]["sender_id"] == "assistant"
    assert d[0]["role"] == "user" and d[0]["sender_id"] == "observer"
    assert c[0]["content"] == d[0]["content"] == "John: Hi"
    assert c[1] == d[1] and c[1]["timestamp"] == d[0]["timestamp"] + 1


def test_visibility_check_does_not_resubmit(tmp_path, monkeypatch):
    calls = []

    def post(key, route, payload):
        calls.append(route)
        if route == "add":
            assert payload["async_mode"] is False
            return dict(status="accumulated", message_count=1)
        if route == "flush":
            return dict(status="extracted")
        assert payload["top_k"] == 10 and payload["include_profile"]
        assert "agent_id" not in payload and "filters" not in payload
        if calls.count("search") == 1:
            return dict(episodes=[], unprocessed_messages=["Maple"])
        return dict(episodes=[dict(episode="Maple")])

    monkeypatch.setattr(compare_everos, "post", post)
    monkeypatch.setattr(compare_everos.time, "sleep", lambda _: None)
    for _ in range(2):
        compare_everos.measure("mock", tmp_path / "test", [{}], ["name?"], "Maple")
    assert calls == ["add", "flush", "search", "search"]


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
