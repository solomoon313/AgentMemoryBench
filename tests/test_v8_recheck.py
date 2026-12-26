import json
from hashlib import sha256
import pytest
from judge_v8.evidence import rejected_attempts, side
from judge_v8.recheck import missing_steps


def test_receipt_alignment():
    a = dict(type="tool_use", id="a", name="mcp__amb__bash", input={"command": "x"})
    b = dict(type="tool_use", id="b", name="mcp__amb__bash_action", input={"script": "x"})
    error = dict(type="tool_result", tool_use_id="a", is_error=True, content="invalid")
    msg = dict(role="user", content=[error])
    t = dict(
        turns=[
            dict(action=dict(content=[a]), response=dict(messages=[msg])),
            dict(action=dict(content=[b])),
        ]
    )

    def worker(call):
        return dict(
            action=dict(
                tool_calls=[
                    dict(function=dict(name=call["name"][10:], arguments=json.dumps(call["input"])))
                ]
            )
        )

    w = worker(b)
    w["response"] = dict(finish=True)
    req = [{}, dict(messages=[msg])]
    assert rejected_attempts(t, req, [w]) == {"a": "invalid"}
    t["worker"] = dict(turns=[worker(a), w])
    assert rejected_attempts(t, req, t["worker"]["turns"]) == {}
    assert missing_steps(t) == [
        dict(step=1, total=2, ordered_match=True, error_receipt=True, later_finish=True)
    ]
    with pytest.raises(ValueError, match="unresolved"):
        rejected_attempts(t, req, [worker(a)])


@pytest.mark.parametrize("is_text", [True, False])
def test_first_exit(tmp_path, is_text):
    action = (
        dict(content=" reply ")
        if is_text
        else dict(tool_calls=[dict(id="c", function=dict(name="act", arguments="{}"))])
    )
    t = dict(
        task="kg-std",
        index=1,
        initial=dict(messages=[dict(content="test")]),
        cli=dict(result="reply", exit_code=0),
        status="agent stopped early",
        reward=0,
        turns=[dict(action=action, response=dict(finish=False, messages=[]))],
    )
    rec = dict(
        task=t["task"],
        index=1,
        position=1,
        kind="execution",
        reward=0,
        actions=1,
        injected_tokens=0,
        status=t["status"],
    )
    (tmp_path / "r").write_text(json.dumps(dict(record=rec)))
    (tmp_path / "t").write_text(json.dumps(t))
    legacy = dict(
        first_check="reconstructed",
        question="test",
        target="kg-std/1",
        rewards=[0, 1],
        mark=20,
        memory="",
        sha256=sha256(b"").hexdigest(),
        injected_tokens=0,
        trace="t",
    )
    args = (
        dict(
            source_position=1,
            kind="execution",
            target_id="kg-std/1",
            segment=20,
            replay=[dict(reward=1)],
        ),
        dict(checkpoint="r", trace="t", reward=0),
        tmp_path,
        legacy,
    )
    with pytest.raises(ValueError):
        side(*args)
    _, events, flags = side(*args, recheck=True)
    assert events[-2]["text"].strip() == "reply" and "text_exit" in flags
    t["cli"]["exit_code"] = 1
    (tmp_path / "t").write_text(json.dumps(t))
    with pytest.raises(ValueError):
        side(*args, recheck=True)
