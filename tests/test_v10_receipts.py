"""Offline Messages-v1 receipt tests. Run with the benchmark on PYTHONPATH."""

from types import SimpleNamespace
from copy import deepcopy
import pytest
from agentmemorybench.tracing.messages import model_trace
from judge_v10.receipts import audit_receipts, add_result_hashes

L, M, T, C = (
    "lock_decision",
    "get_injected_memory",
    "get_trajectory",
    "commit_attribution",
)


def fixture(groups=((L,), (M, T), (C,)), *, rewrite=False):
    messages = [dict(role="user", content="task")]
    history, calls, turns = [], [], []
    for group in groups:
        blocks, responses = [], []
        for tool in group:
            key = str(len(calls))
            args = {"id": key}
            text = "result_" + key
            calls.append(dict(tool=tool, args=args, error=None))
            blocks.append(dict(type="tool_use", id=key, name="mcp__amb__" + tool, input=args))
            turns.append(dict(response=dict(messages=[dict(content=text)])))
            responses.append(
                dict(
                    type="tool_result",
                    tool_use_id=key,
                    content=text if tool == L else [dict(type="text", text=text)],
                )
            )
        action = dict(role="assistant", content=blocks)
        if rewrite and C in group:
            messages = messages[-2:]
        history.append((dict(messages=deepcopy(messages)), dict(action=action, http_status=200)))
        messages.extend([action, dict(role="user", content=responses)])
    initial, wire = model_trace(history)
    row = dict(calls=calls, verdict=dict(label="related"))
    add_result_hashes(row, SimpleNamespace(turns=turns))
    return row, dict(capture="messages-v1", initial=initial, turns=wire)


def test_parallel_and_post_commit_timeout():
    row, trace = fixture()
    row["calls"][1:3] = reversed(row["calls"][1:3])
    trace["turns"].append(dict(capture_error="timeout"))
    result = audit_receipts(row, trace)
    assert result["ok"] and result["commit_turn"] == 3
    assert [v["tool"] for v in result["verified"]] == [L, T, M]


@pytest.mark.parametrize(
    "groups,reason",
    [
        (((L, M), (C,)), "memory_before_lock_receipt"),
        (((L,), (M, C)), "same_turn_as_commit"),
        (((L,), (M,), (T, C)), "same_turn_as_commit"),
        (((L,), (C,)), "missing_memory_read"),
        (((M,), (C,)), "missing_or_duplicate_lock"),
    ],
)
def test_order(groups, reason):
    assert audit_receipts(*fixture(groups))["reason"] == reason


@pytest.mark.parametrize("change", ["equal_length", "error", "duplicate", "absent", "fake_id"])
def test_receipt_changes(change):
    row, trace = fixture()
    receipts = trace["turns"][1]["response"]["messages"][0]["content"]
    if change == "equal_length":
        receipts[0]["content"][0]["text"] = "result_9"
    if change == "error":
        receipts[0]["is_error"] = True
    if change == "duplicate":
        receipts.append(receipts[0])
    if change == "absent":
        del receipts[0]
    if change == "fake_id":
        receipts[0]["tool_use_id"] = "foreign"
    assert audit_receipts(row, trace)["reason"] == "receipt_missing_or_changed"


def test_rewritten_history():
    assert audit_receipts(*fixture(rewrite=True))["reason"] == "receipt_missing_or_changed"


def test_lock_missing_at_read_but_present_at_commit():
    row, trace = fixture()
    delta = trace["turns"][0]["response"]["messages"].pop()
    trace["turns"][1]["response"]["messages"].append(delta)
    assert audit_receipts(row, trace)["reason"] == "lock_receipt_missing_at_read"


def test_unknown_provenance():
    row, trace = fixture()
    assert audit_receipts(row, {})["reason"] == "missing_capture"
    del row["calls"][1]["result_sha256"]
    assert audit_receipts(row, trace)["reason"] == "missing_result_hash"
    trace["turns"][1]["action"]["content"][0]["id"] = "0"
    assert audit_receipts(row, trace)["reason"] == "ambiguous_order_or_id"


def test_failed_commit_then_retry():
    row, trace = fixture(((L,), (M,), (C,), (C,)))
    row["calls"][2]["error"] = "invalid quote"
    assert audit_receipts(row, trace)["ok"]


@pytest.mark.parametrize("batch", [True, False])
def test_real_session(batch):
    """The same accepted MCP commit can have valid or missing model evidence."""
    from judge_v8.runner import Session
    from judge_v9.judge import Judge

    case = {"task": "direction"}
    for side in "AB":
        events = [dict(id=side + "2", step=1, kind="answer", text="east", visible_steps=[])]
        if side == "B":
            events.insert(0, dict(id="B1", step=1, kind="memory", text="east", visible_steps=[1]))
        case[side] = dict(events=events, gaps=[], reward=int(side == "A"))
    judge = Judge(dict(id="sample", meta=dict(kind="qa", target="dummy"), case=case))
    session = Session(judge)
    actions = [
        (L, dict(a=judge.decisions["A"][0], b=judge.decisions["B"][0], reason="check")),
        (M, dict(side="both", mode="full")),
        (
            C,
            dict(
                label="insufficient",
                reason="equivalent",
                alternative="grader",
                scoring_review=True,
            ),
        ),
    ]
    messages = [dict(role="user", content=judge.user)]
    history = []
    for indices in [[0], [1, 2]] if batch else [[0], [1], [2]]:
        calls = []
        responses = []
        for index in indices:
            tool, args = actions[index]
            session.call_tool(tool, **args)
            text = session.turns[-1]["response"]["messages"][0]["content"]
            key = str(index)
            calls.append(dict(type="tool_use", id=key, name="mcp__amb__" + tool, input=args))
            responses.append(dict(type="tool_result", tool_use_id=key, content=text))
        action = dict(role="assistant", content=calls)
        history.append((dict(messages=deepcopy(messages)), dict(action=action)))
        messages.extend([action, dict(role="user", content=responses)])
    assert judge.verdict["label"] == "insufficient"
    initial, turns = model_trace(history)
    row = dict(calls=session.calls, verdict=judge.verdict)
    add_result_hashes(row, session)
    audit = audit_receipts(row, dict(capture="messages-v1", initial=initial, turns=turns))
    assert audit["reason"] == ("same_turn_as_commit" if batch else "verified")
