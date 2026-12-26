import json
from hashlib import sha256
from scripts.review_history import inspect_history, resolve, PREFIX, SEP


def sample():
    first = dict(role="user", content=PREFIX + "memo" + SEP + "buy")
    act = dict(role="assistant", content=[dict(type="tool_use", id="1", name="click", input={})])
    reply = dict(role="user", content=[dict(type="tool_result", tool_use_id="1", content="ok")])
    return dict(
        capture="messages-v1",
        task="webshop-std",
        index=1,
        worker=dict(request="buy"),
        initial=dict(messages=[first]),
        turns=[
            dict(action=act, response=dict(replace_history=True, messages=[first, act, reply])),
            dict(action=dict(role="assistant", content="done")),
        ],
    )


def test_reset():
    t = sample()
    assert inspect_history(t, 4) == dict(
        check="linked", resets=[1], initial_visible=[1, 2], steps=2, tools=1
    )
    msgs = t["turns"][0]["response"]["messages"]
    msgs[0] = dict(role="user", content="buy")
    assert "initial_prompt_changed" in inspect_history(t, 4)["check"]
    msgs.pop()
    assert "unmatched_result" in inspect_history(t, 4)["check"]


def test_merge(tmp_path):
    root = tmp_path / "streamicl"
    (root / "s").mkdir(parents=True)
    (root / "s" / "trace").write_text(json.dumps(sample()))
    c = dict(
        stream="s",
        source_position=5,
        target_id="webshop-std/1",
        kind="execution",
        online=dict(reward=0),
        replay=[dict(round=40, trace="trace", reward=1)],
    )
    row = dict(
        before="First",
        after="M40",
        reward_a="0",
        reward_b="1",
        stream="s",
        method="streamicl",
        position="5",
        target_id=c["target_id"],
        state="FS",
        kind="execution",
        issue_a="legacy_or_empty",
        issue_b="history_replaced",
        chars_b="4",
        domain="webshop-std",
    )
    f = dict(
        first_check="reconstructed",
        target=c["target_id"],
        mark=40,
        rewards=[0, 1],
        memory="memo",
        sha256=sha256(b"memo").hexdigest(),
        question="buy",
    )
    first = {("streamicl", "s", 5): f}
    assert resolve(row, tmp_path, root, c, first)["status"] == "candidate"
    f["question"] = "different"
    assert resolve(row, tmp_path, root, c, first)["status"] == "review"
