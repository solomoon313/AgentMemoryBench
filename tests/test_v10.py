import json
from hashlib import sha256

import pytest

from intervention.link import match
from judge_v10.judge import PROTOCOLS, display
from judge_v10.__main__ import audit
from judge_v8.runner import Session
from agentmemorybench.tracing.messages import model_trace


def case(what="red express", decision="red express", dup=False, qa=True):
    m = dict(
        method="probe",
        kind="qa" if qa else "execution",
        target="toy",
        stream="s",
        position=6,
        before="First",
        after="M40",
        rewards=[1, 0],
    )
    c = dict(task="Select a train")
    for s, choice in (("A", "blue local"), ("B", decision)):
        text = "use " + (what if s == "A" else "red express")
        memory = dict(
            kind="memory",
            id=s + "m1",
            text=text,
            step=1,
            rank=1,
            visible_steps=[1],
            offset=0,
            origin="injection",
            unit="item",
        )
        events = [memory]
        if s == "B" and dup:
            events.append(dict(memory, id="Bm2"))
        events.append(dict(kind="answer" if qa else "action", id=s + "d", text=choice, step=1))
        if not qa:
            events.append(dict(kind="observation", id=s + "o", text="submitted", step=1))
        c[s] = dict(events=events, gaps=[], reward=int(s == "A"))
    return dict(id="blind", meta=m, case=c)


def attempt(item, variant="direct", swap=False):
    j = PROTOCOLS[variant](display(item, swap))
    s = j.mapping["B"]
    assert "Gaps:" not in j.user and j.decisions["A"] == ["A1"] and j.decisions["B"] == ["B1"]
    lock = dict(a="A1", b="B1", reason="Different train")
    if variant in ("direct", "reviewed"):
        lock["choice_" + s.lower()] = "red express"
    if variant == "frozen":
        lock["anchor_" + s.lower()] = "red express"
    session = Session(j)
    history = []
    msgs = [dict(role="user", content=j.user)]

    def call(tool, args):
        nonlocal msgs
        session.call_tool(tool, **args)
        t = session.turns[-1]["response"]["messages"][0]["content"]
        assert not session.calls[-1]["error"], session.calls[-1]["error"]
        n = str(len(history))
        action = dict(
            role="assistant",
            content=[dict(type="tool_use", name="mcp__amb__" + tool, id=n, input=args)],
        )
        history.append((dict(messages=msgs), dict(action=action)))
        msgs = msgs + [
            action,
            dict(role="user", content=[dict(type="tool_result", tool_use_id=n, content=t)]),
        ]
        return json.loads(t)

    revealed = call("lock_decision", lock)
    assert "earlier" not in revealed and "scores" not in revealed
    call("get_injected_memory", dict(side="both", mode="full"))
    args = dict(
        label="related",
        memory_id=j.memory[s][0],
        quote="use red express",
        reason="Direct selection matches",
        alternative="Independent choice",
    )
    if j.qa:
        args["scoring_review"] = False
    else:
        call("get_trajectory", dict(side="both", start=1, end=1))
        args.update(outcome_a_id="A2", outcome_b_id="B2")
    if variant != "frozen":
        args["anchor"] = "red express"
    if variant != "anchor":
        args.update(mechanism="adoption", challenge="This choice differs from the other reply")
    call("commit_attribution", args)
    initial, turns = model_trace(history)
    row = dict(verdict=j.verdict, calls=session.calls)
    audit(row, dict(capture="messages-v1", initial=initial, turns=turns), session)
    assert row["receipt_audit"]["ok"]
    return row


@pytest.mark.parametrize("variant", PROTOCOLS)
@pytest.mark.parametrize("swap", [True, False])
def test_positive_control(variant, swap):
    row = attempt(case("blue reference"), variant, swap)
    assert row["verdict"]["side"] == "B"
    assert row["verdict"]["outcome_on_cited_side"] == "failure"
    assert "effect" not in row["verdict"]


@pytest.mark.parametrize(
    "kw", [{}, dict(what="green", dup=True), dict(what="green", decision="I ruled out red express")]
)
def test_direct_abstention(kw):
    with pytest.raises(AssertionError, match="Shared|negation"):
        attempt(case(**kw))


def test_link_to_exact_unit():
    item = case("green")
    row = attempt(item)
    item["meta"]["boundaries"] = {"B": {"sha256": "original"}}
    case_info = dict(
        item["meta"],
        mark=40,
        arms={"original": dict(sha256="original")},
        edit=dict(offset=0, unit_sha256=sha256(b"use red express").hexdigest()),
    )
    assert match(case_info, item, row) == "same_later_unit"
    row["verdict"]["side"] = "A"
    assert match(case_info, item, row) == "different_evidence"
    row["receipt_audit"]["ok"] = False
    assert match(case_info, item, row) == "unverified_or_pending"


def test_runner_once_on_failed_receipt(monkeypatch):
    from types import SimpleNamespace
    from judge_v8.runner import run
    from agentmemorybench.agents import claude_code
    from unittest.mock import Mock

    def fake(session, **kwargs):
        session.judge.verdict = dict(label="insufficient")
        return dict(result="ok", exit_code=0, is_error=False)

    monkeypatch.setattr(claude_code, "run_claude", fake)
    callback = Mock(side_effect=audit)
    row = run(
        display(case()),
        SimpleNamespace(effort="low", claude="claude", timeout=5),
        judge_cls=PROTOCOLS["direct"],
        variant="test",
        receipt_hook=callback,
    )
    callback.assert_called_once()
    assert "verdict" not in row and row["receipt_audit"]["reason"] == "missing_capture"
    assert row["unverified_verdict"]["label"] == "insufficient"


def test_provisional_mentions_do_not_prove_adoption():
    for item in [
        case("green", decision="I would have chosen red express. I took another train."),
        case("green"),
    ]:
        if "would" not in item["case"]["B"]["events"][-1]["text"]:
            item["case"]["B"]["events"][0]["text"] = "Avoid red express."
        with pytest.raises(AssertionError, match="alternative|ambiguous"):
            attempt(item)


@pytest.mark.parametrize("swap", [True, False])
def test_forced_gap_has_no_content_claim(swap):
    x = case(qa=False)
    x["case"]["A"]["gaps"] = ["Only first-step exposure verified"]
    for side in "AB":
        x["case"][side]["events"][1]["step"] = 9
    j = PROTOCOLS["reviewed"](display(x, swap))
    r = j.call("lock_decision", dict(a="A1", b="B1", reason="different choices"))
    assert r["allowed_labels"] == ["insufficient"]
    j.call("get_injected_memory", dict(side="both", mode="overview"))
    a = dict(
        label="insufficient",
        reason="No matching memory",
        alternative="guess",
        mechanism="ambiguous",
    )
    with pytest.raises(ValueError, match="exclusion"):
        j.call("commit_attribution", a)
    j.call("commit_attribution", dict(a, mechanism="gap"))
    assert j.verdict["reason"] is None and j.verdict["unread"] == 2
    assert j.verdict["evidence_status"] == "forced_gap"
    assert j.verdict["gap_records"] == {"A": ["Only first-step exposure verified"]}


def test_semantic_abstention_needs_all_units():
    j = PROTOCOLS["reviewed"](display(case()))
    j.call("lock_decision", dict(a="A1", b="B1", reason="different choices"))
    j.call("get_injected_memory", dict(side="both", mode="overview"))
    a = dict(
        label="insufficient",
        reason="shared",
        alternative="guess",
        mechanism="shared",
        scoring_review=False,
    )
    for side in "AB":
        with pytest.raises(ValueError, match="Unread"):
            j.call("commit_attribution", a)
        j.call("get_injected_memory", dict(side=side, mode="full"))
    with pytest.raises(ValueError, match="No recorded gap"):
        j.call("commit_attribution", dict(a, mechanism="gap"))
    j.call("commit_attribution", a)
    assert j.verdict["evidence_status"] == "full_read" and j.verdict["unread"] == 0
