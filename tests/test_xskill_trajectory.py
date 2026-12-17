import json
from pathlib import Path

import pytest

from agentmemorybench.memories.xskill.trajectory import convert

RAW = (Path(__file__).parent / "fixtures/xskill_sql.jsonl").read_text(encoding="utf8")


def test_short_b_matches_upstream():
    upstream = pytest.importorskip("xskill.ecosystems.claude_code")
    assert convert(RAW, view="B") == upstream._adapt_claude_code_jsonl(RAW, {})


def test_locomo_session_lengths():
    from agentmemorybench.environments.locomo import PUBLIC, load_histories

    if not PUBLIC.exists():
        pytest.skip("Requires local LoCoMo-Refined data")
    for history in load_histories().values():
        for session in history.sessions.values():
            raw = json.dumps(dict(type="user", message=dict(content=session)))
            md, meta = convert(raw, view="B")
            assert session in md and meta["query"] == session == meta["timeline"][0]["content"]


@pytest.mark.parametrize("view", "ABCD")
def test_skill_views(view):
    md, meta = convert(RAW, view=view, reward=1)
    assert ("## Tool Call: Skill" in md) == (view != "A")
    assert ("Launching skill" in md) == (view != "A")
    assert ("VIOLET-73" in md) == (view in "BC")
    assert md.count("## User\n") == (2 if view == "B" else 1)
    assert md.count("## Initial Query\n") == 1
    assert md.count("## Tool Output: mcp__amb__execute_sql") == 2
    assert md.endswith("## Environment Feedback\n\nReward: 1\n")
    assert [t["output"] for t in meta["tool_calls"] if t["tool"] != "Skill"] == [
        "Year INTEGER, Title TEXT",
        "River, 1998; Sunset, 1998",
    ]
    if view == "C":
        assert "VIOLET-73" in meta["tool_calls"][0]["output"]


def test_no_character_caps():
    text = "dialogue\u2028" * 650 + "END"

    def msg(role, content):
        return json.dumps(dict(type=role, message=dict(content=content)), ensure_ascii=False)

    raw = "\n".join(
        [
            msg("user", text),
            msg("user", [dict(type="text", text=text)]),
            msg(
                "assistant",
                [
                    dict(type="text", text=text),
                    dict(type="tool_use", name="query", id="one", input=dict(q=text)),
                ],
            ),
            msg("user", [dict(type="tool_result", tool_use_id="one", content=text)]),
        ]
    )
    md, meta = convert(raw, view="B")
    assert meta["query"] == text
    assert md.count(text) == 6
    assert meta["tool_calls"][0]["output"] == text
    assert "Environment Feedback" not in md
