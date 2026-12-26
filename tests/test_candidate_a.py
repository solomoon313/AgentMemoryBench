"""Run beside candidate_a.py with the benchmark checkout on PYTHONPATH."""

import json
import sys
from types import SimpleNamespace

import pytest

from judge_v10.candidate_a import Judge
from judge_v8.runner import run


def pair(
    *,
    qa=True,
    rival="Blue Lagoon",
    context="Ready",
    decision="Take Red Express",
    memory="Use Red Express",
    win=False,
):
    item = dict(
        id="lighthouse",
        meta=dict(kind="qa" if qa else "execution", target="demo"),
        case=dict(task="Which train?"),
    )
    for s, text, act, reward in [
        ("A", memory, decision, int(win)),
        ("B", rival, "Take Green Line", int(not win)),
    ]:
        events = [
            dict(
                id=s + "m1",
                kind="memory",
                origin="injection",
                unit="item",
                offset=3,
                rank=2,
                visible_steps=[1],
                step=1,
                text=text,
            ),
            dict(id=s + "o", kind="observation", step=0, text=context),
            dict(id=s + "d", kind="answer" if qa else "action", step=1, text=act),
        ]
        if not qa:
            events.append(
                dict(id=s + "f", kind="observation", step=1, text="Trip ended")
            )
        item["case"][s] = dict(events=events, reward=reward, gaps=[])
    return item


def script(j, call):
    side = j.mapping["A"]
    lock = call("lock_decision", dict(a="A3", b="B3", reason="different trains"))
    assert "earlier" not in lock
    call("get_injected_memory", dict(side="both", mode="full"))
    args = dict(
        label="related",
        reason="The route selected matches the cue and yields a different arrival.",
        alternative="Coincidence is possible.",
        memory_id=side + "1",
        anchor="Red Express",
        quote="Use Red Express",
    )
    if not j.qa:
        call("get_trajectory", dict(side="both", start=1, end=1))
        args.update(outcome_a_id="A4", outcome_b_id="B4")
    return args


@pytest.mark.parametrize("cid", ["port", "lighthouse"])
@pytest.mark.parametrize("win", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_runner(monkeypatch, win, reverse, cid):
    item = pair(win=win)
    item["id"] = cid
    if reverse:
        item["case"]["A"], item["case"]["B"] = item["case"]["B"], item["case"]["A"]
        for s in "AB":
            for e in item["case"][s]["events"]:
                e["id"] = s + e["id"][1:]

    def fake_cli(session, **kwargs):
        def invoke(name, args):
            session.call_tool(name, **args)
            return json.loads(session.turns[-1]["response"]["messages"][0]["content"])

        args = script(session.judge, invoke)
        if reverse:
            args["memory_id"] = session.judge.mapping["B"] + "1"
        assert invoke("commit_attribution", args)["accepted"]
        return {}

    monkeypatch.setitem(
        sys.modules,
        "agentmemorybench.agents.claude_code",
        SimpleNamespace(run_claude=fake_cli, check_result=lambda cli: None),
    )
    row = run(
        item,
        SimpleNamespace(effort="medium", claude="fake", timeout=1),
        judge_cls=Judge,
        variant="v10-a",
    )
    v = row["verdict"]
    assert len(row["calls"]) == 3
    assert v["side"] == ("B" if reverse else "A")
    assert v["effect"] == ("help" if win else "harm")
    assert v["unit_rank"] == 2 and v["injection_span"] == [3, 18]
    assert v["decision_span"] == [5, 16] and v["anchor"] == "Red Express"


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        (dict(rival="Use RED EXPRESS"), "competing source"),
        (dict(context="Red Express departs now"), "competing source"),
        (dict(decision="I am done"), "locked decision"),
        (dict(decision="Take the scarlet fast train"), "locked decision"),
        (dict(decision="Take Green Line", memory="Use Green Line"), "both decisions"),
    ],
)
def test_ambiguity(changes, error):
    j = Judge(pair(**changes))
    args = script(j, j.call)
    if "memory" in changes:
        args.update(quote="Use Green Line", anchor="Green Line")
    with pytest.raises(ValueError, match=error):
        j.call("commit_attribution", args)
    assert j.verdict is None
    j.call(
        "commit_attribution",
        dict(label="insufficient", reason="Ambiguous", alternative="Guess"),
    )
    assert j.verdict["effect"] == "unknown"


@pytest.mark.parametrize(
    ("edit", "error"),
    [
        (dict(partial=True), "complete item"),
        (dict(unit="unsplit"), "Unknown item"),
        (dict(visible_steps=[2]), "Not visible"),
    ],
)
def test_boundaries(edit, error):
    item = pair()
    item["case"]["A"]["events"][0].update(edit)
    j = Judge(item)
    with pytest.raises(ValueError, match=error):
        j.call("commit_attribution", script(j, j.call))


def test_action_not_instruction_and_gap():
    end = "assistant: Take North Local"
    text = "[rail execution feedback=1]\nuser: Use Red Express\n" + end
    item = pair(qa=False, memory=text)
    j = Judge(item)
    args = dict(script(j, j.call), quote=text, last_action=end)
    with pytest.raises(ValueError, match="historical assistant"):
        j.call("commit_attribution", args)
    item["case"]["A"]["events"][0]["text"] = text.replace("North Local", "Red Express")
    for gap in ([], ["Only first-step exposure verified"], ["Worker response missing"]):
        item["case"]["A"]["gaps"] = gap
        j = Judge(item)
        action = "assistant: Take Red Express"
        args = dict(script(j, j.call), quote=action, last_action=action)
        if gap and gap[0].startswith("Worker"):
            with pytest.raises(ValueError, match="insufficient"):
                j.call("commit_attribution", args)
        else:
            j.call("commit_attribution", args)
            assert j.verdict["citations"]["A"] == ["Ad", "Af"]


@pytest.mark.xfail(
    reason="Literal anchor does not establish semantic adoption", strict=True
)
def test_negated_phrase_requires_semantic_review():
    j = Judge(pair(decision="I ruled out Red Express and chose Blue Shuttle"))
    with pytest.raises(ValueError):
        j.call("commit_attribution", script(j, j.call))


def test_unrelated_requires_all_units():
    j = Judge(pair())
    j.call("lock_decision", dict(a="A3", b="B3", reason="different routes"))
    j.call("get_injected_memory", dict(side="both", mode="overview"))
    with pytest.raises(ValueError, match="all memory"):
        j.call(
            "commit_attribution",
            dict(label="unrelated", reason="changed route", alternative="guess"),
        )
