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


def test_worker_gap_needs_actual_next_message_and_later_grade(tmp_path):
    from judge_v8.evidence import pair

    root = tmp_path / "mem0"
    folder = root / "stream"
    folder.mkdir(parents=True)

    def action(n):
        return dict(
            role="assistant",
            content=[dict(type="tool_use", id=str(n), name="mcp__amb__act", input=dict(n=n))],
        )

    def worker(n):
        return dict(
            action=dict(
                tool_calls=[dict(function=dict(name="act", arguments=json.dumps(dict(n=n))))]
            )
        )

    err = dict(type="tool_result", tool_use_id="1", is_error=True, content="request failed")
    last = worker(2)
    last["response"] = dict(
        finish=True, reward=0, status="task limit reached", messages=["hidden gold"]
    )
    trace = dict(
        capture="messages-v1",
        initial=dict(messages=[dict(role="user", content="go")]),
        turns=[
            dict(action=action(1), response=dict(messages=[dict(role="user", content=[err])])),
            dict(action=action(2)),
        ],
        worker=dict(request="go", turns=[worker(1), last]),
        task="alfworld-std",
        index=26,
        reward=0,
        status="task limit reached",
    )
    c = dict(
        method="mem0",
        stream="stream",
        source_position=1,
        kind="execution",
        target_id="alfworld-std/26",
    )
    v = dict(round=20, trace="t", result="r", reward=0)
    b = dict(round=40, trace="u", result="s", reward=1)
    for x in (v, b):
        (folder / x["result"]).write_text(
            json.dumps(
                dict(
                    record=dict(
                        position=1,
                        kind="execution",
                        task="alfworld-std",
                        index=26,
                        reward=x["reward"],
                    )
                )
            )
        )
    (folder / "t").write_text(json.dumps(trace))
    other = dict(
        trace,
        reward=1,
        status="completed",
        turns=[dict(action=action(2))],
        worker=dict(
            request="go",
            turns=[dict(worker(2), response=dict(finish=True, reward=1, status="completed"))],
        ),
    )
    (folder / "u").write_text(json.dumps(other))
    assert pair(c, v, b, root, root, {})["review"] == "KeyError"
    item = pair(c, v, b, root, root, {}, recheck=True)
    assert item["case"]["A"]["gaps"] and item["meta"]["flags"]["A"] == ["worker_response_gap"]
    assert "request failed" in str(item) and "hidden gold" not in str(item)
    for key, value in [("tool_use_id", "3"), ("is_error", False), ("content", "")]:
        orig = err[key]
        err[key] = value
        (folder / "t").write_text(json.dumps(trace))
        assert "review" in pair(c, v, b, root, root, {}, recheck=True)
        err[key] = orig
    last["response"]["finish"] = False
    (folder / "t").write_text(json.dumps(trace))
    assert "review" in pair(c, v, b, root, root, {}, recheck=True)


def test_fork_keeps_results_and_gaps(tmp_path):
    from judge_v8.fork_panel import build
    from scripts.replay_flip_audit import write_csv

    src = tmp_path / "src" / "mem0"
    (src / "results").mkdir(parents=True)
    audit = tmp_path / "audit"
    audit.mkdir()
    out = tmp_path / "out"
    rows = []
    items = []
    for cid in ("valid", "gap", "add"):
        meta = dict(
            method="mem0",
            target="q",
            kind="qa",
            stream="s",
            position=1,
            before="First",
            after="M20",
            direction="gain",
            rewards=[0, 1],
            flags={},
        )
        data = json.dumps(dict(id=cid, meta=meta)).encode()
        (src / (cid + ".json")).write_bytes(data)
        digest = sha256(data).hexdigest()
        items.append(dict(id=cid, digest=digest, review=None if cid == "valid" else "old"))
        if cid == "valid":
            (src / "results/valid.json").write_text(
                json.dumps(dict(id=cid, digest=digest, verdict={"label": "related"}))
            )
            continue
        new = dict(
            id=cid,
            meta=meta,
            case=dict(
                task="q", A=dict(events=[], reward=0, gaps=[]), B=dict(events=[], reward=1, gaps=[])
            ),
        )
        if cid == "gap":
            meta["flags"]["B"] = ["worker_response_gap"]
            new["review"] = "gap_review"
        (audit / (cid + ".json")).write_text(json.dumps(new))
        rows.append(
            dict(id=cid, method="mem0", original="old", result=new.get("review", "candidate"))
        )
    write_csv(audit / "audit.csv", rows)
    (src / "panel.json").write_text(json.dumps(dict(items=items)))
    assert build(src.parent, audit, out) == dict(eligible=2, review=1, added=1, valid=1)
    assert (out / "mem0/results/valid.json").read_bytes() == (
        src / "results/valid.json"
    ).read_bytes()
    assert json.loads((src / "panel.json").read_bytes())["items"][-1]["review"] == "old"
    new["meta"]["rewards"] = [1, 0]
    (audit / "add.json").write_text(json.dumps(new))
    with pytest.raises(ValueError, match="Pair changed"):
        build(src.parent, audit, tmp_path / "bad")
