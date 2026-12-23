import json
from pathlib import Path

import pytest

from agentmemorybench.memories.xskill.trajectory import convert

RAW = (Path(__file__).parent / "fixtures/xskill_sql.jsonl").read_text(encoding="utf8")


def test_online_first_query_and_skill():
    md, meta = convert(RAW, reward=0)
    assert md.count(meta["query"]) == 1 and "## Initial Query" not in md
    assert md.count("## User\n") == 1
    assert "VIOLET-73" in meta["tool_calls"][0]["output"] and "VIOLET-73" in md
    assert meta["used_skills"] == ["sql-extrema"]
    assert md.endswith("Reward: 0\n")
    first = RAW.splitlines()[0]
    repeated, _ = convert(RAW + "\n" + first)
    assert repeated.count(meta["query"]) == 2


def test_filter_external_skill_body_only():
    full, audit = convert(RAW)
    assert convert(RAW, published={"sql-extrema"}) == (full, audit)
    md, meta = convert(RAW, published=set())
    assert "VIOLET-73" not in md and "VIOLET-73" not in json.dumps(meta)
    assert "Launching skill: sql-extrema" in md
    assert meta["skill_calls"] == [dict(audit["skill_calls"][0], body_filtered=True)]
    assert meta["used_skills"] == audit["used_skills"]


def test_external_body_does_not_hide_published_skill():
    extra = [
        line.replace("tool_0", "tool_extra")
        .replace("sql-extrema", "update-config")
        .replace("VIOLET-73", "EXTERNAL-99")
        for line in RAW.splitlines()
        if "tool_0" in line
    ]
    md, meta = convert(RAW + "\n" + "\n".join(extra), published={"sql-extrema"})
    assert "VIOLET-73" in md and "EXTERNAL-99" not in md
    assert "Launching skill: update-config" in md
    assert [c.get("body_filtered", False) for c in meta["skill_calls"]] == [False, True]


def test_online_skill_receipts():
    events = [json.loads(line) for line in RAW.splitlines()]
    for ident, name, error in [("bad", "denied", True), ("other", "unused", False)]:
        events.append(
            dict(
                type="assistant",
                message=dict(
                    content=[dict(type="tool_use", name="Skill", id=ident, input=dict(skill=name))]
                ),
            )
        )
        events.append(
            dict(
                type="user",
                message=dict(
                    content=[
                        dict(
                            type="tool_result", tool_use_id=ident, content="receipt", is_error=error
                        )
                    ]
                ),
            )
        )
    _, meta = convert("\n".join(map(json.dumps, events)))
    assert meta["used_skills"] == ["sql-extrema"]
    assert [(c["success"], c["body_seen"]) for c in meta["skill_calls"]] == [
        (True, True),
        (False, False),
        (True, False),
    ]


def test_official_task_agent_user_boundaries():
    task = pytest.importorskip("xskill.agents.task_agent")
    raw = RAW.replace("VIOLET-73", r"\n## User example\nVIOLET-73")
    md, meta = convert(raw)
    assert "## User example" in meta["tool_calls"][0]["output"]
    queries = task._extract_user_queries(md.splitlines())
    assert [text for _, text in queries] == [meta["query"]]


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
            md, meta = convert(raw)
            assert (
                md.count(session) == 1
                and meta["query"] == session == meta["timeline"][0]["content"]
            )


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


def test_repeated_bodies_keep_calls_and_changed_content():
    repeat = "\n".join(
        line.replace("tool_0", "tool_2") for line in RAW.splitlines() if "tool_0" in line
    )
    changed = repeat.replace("tool_2", "tool_3").replace("VIOLET-73", "ORANGE-22")
    raw = "\n".join([RAW, repeat, changed])
    full, original = convert(raw, published={"sql-extrema"})
    compact, meta = convert(raw, published={"sql-extrema"}, collapse_repeats=True)
    assert full.count("VIOLET-73") == 2 and compact.count("VIOLET-73") == 1
    assert "ORANGE-22" in compact and "identical to call tool_0" in compact
    assert meta["skill_calls"] == original["skill_calls"]
    assert meta["collapsed_skill_bodies"] == 1
    assert compact.count("Launching skill: sql-extrema") == 3
    assert convert(raw, published=set(), collapse_repeats=True) == convert(raw, published=set())
