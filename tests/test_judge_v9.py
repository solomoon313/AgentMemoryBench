import hashlib
import json
import pytest
from judge_v9.native import units, upgrade
from judge_v9.judge import Judge
from scripts.replay_flip_audit import PREFIX, SEP

END = 'assistant: take_action({"action": "go to shelf 3"})'
HISTORY = (
    '[alfworld-std execution feedback=1]\nuser: inspect item\n\nassistant: take_action({"action": "inspect item"})\n\ntool: ok\n\n'
    + END
)


def test_visible_native_boundaries():
    values = [HISTORY, "two\n\nstill two", "third", "fourth"]
    payload = "\n\n".join(values)
    parts = units("streamicl", payload, {"injected_items": 4}, values)
    assert len(parts) == 4 and parts[0]["text"].endswith(END)
    assert all(payload[e["offset"] : e["offset"] + len(e["text"])] == e["text"] for e in parts)
    parts = units("chunk-rag", payload[:22], {"injected_items": 1}, values)
    assert parts[0]["partial"] and parts[0]["text"] == payload[:22]
    tail = units(
        "recent-context", payload[42:], dict(recent_offset_chars=42, injected_items=4), values
    )
    assert tail[0]["partial"] and tail[0]["text"] == HISTORY[42:]
    with pytest.raises(ValueError, match="mismatch"):
        units("streamicl", "changed", {"injected_items": 4}, values)
    assert units("mem0", "a\n\nb", dict(injected_items=3), [])[0]["unit"] == "unsplit"
    book = "## section\n[abc-00001] helpful=0 harmful=0 :: x\n\ny\n[abc-00002] helpful=1 harmful=0 :: z"
    p = units("ace", book, dict(injected_items=1, truncated=False), [book])
    assert [x["unit"] for x in p] == ["section", "bullet", "bullet"]
    assert "".join(x["text"] for x in p) == book


def sample(tmp_path):
    r = tmp_path / "s"
    r.mkdir()
    (r / "checkpoints").mkdir()
    (r / "checkpoints/000000.done.json").write_text(
        json.dumps(dict(entries=[dict(content=HISTORY, chunk=None, position=0)]))
    )
    a = dict(reward=1, checkpoint="ck")
    b = dict(reward=0, result="res", trace="tr", round=60)
    rec = dict(
        reward=1,
        position=1,
        injected_items=1,
        injected_chars=len(HISTORY),
        retrieval=[dict(positions=[0], chunk=None)],
    )
    (r / "ck").write_text(json.dumps(dict(record=rec)))
    (r / "res").write_text(
        json.dumps(
            dict(
                record=dict(rec, reward=0),
                candidates=[dict(content=HISTORY), dict(content="hidden")],
            )
        )
    )
    (r / "tr").write_text(
        json.dumps(dict(initial=dict(messages=[dict(content=PREFIX + HISTORY + SEP + "query")])))
    )
    item = dict(
        id="trial",
        meta=dict(
            kind="execution",
            method="streamicl",
            position=1,
            stream="s",
            before="First",
            after="M60",
            rewards=[1, 0],
            target="alfworld-std/1",
            flags=dict(A=["reconstructed"], B=[]),
        ),
        case=dict(task="query"),
    )
    for s in "AB":
        ev = []
        off = 0
        for t in HISTORY.split("\n\n"):
            ev.append(
                dict(kind="memory", origin="injection", text=t, offset=off, visible_steps=[1])
            )
            off += len(t) + 2
        ev.extend(
            [
                dict(id=s + "50", kind="action", step=1, text="act"),
                dict(id=s + "51", kind="observation", step=1, text="finished"),
            ]
        )
        item["case"][s] = dict(events=ev, reward=int(s == "A"), gaps=[])
    first = {
        ("streamicl", "s", 1): dict(
            memory=HISTORY,
            first_check="reconstructed",
            target="alfworld-std/1",
            sha256=hashlib.sha256(HISTORY.encode()).hexdigest(),
        )
    }
    return upgrade(
        item, dict(target_id="alfworld-std/1", online=a, replay=[b]), tmp_path, tmp_path, first
    )


def test_wrong_terminal_and_task_only_quote(tmp_path):
    item = sample(tmp_path)
    assert "hidden" not in str(item)
    j = Judge(item)
    assert END not in j.user
    mem = "get_injected_memory"
    with pytest.raises(ValueError):
        j.call(mem, dict(side="both", mode="overview"))
    j.call("lock_decision", dict(a="A2", b="B2", reason="diff"))
    response = j.call(mem, dict(side="both", mode="overview"))
    assert response["unread"] == 2
    j.call("get_trajectory", dict(side="both", start=1, end=1))
    args = dict(
        label="related",
        memory_id="A1",
        quote="user: inspect item",
        last_action=END,
        outcome_a_id="A3",
        outcome_b_id="B3",
        reason="why",
        alternative="other",
    )
    with pytest.raises(ValueError, match="in full"):
        j.call("commit_attribution", args)
    full = j.call(mem, dict(side="A", mode="full", memory_id="A1"))
    assert full["rows"][0]["last_recorded_action"] == END and full["unread"] == 1
    with pytest.raises(ValueError, match="specific"):
        j.call("commit_attribution", args)
    args["quote"] = END
    with pytest.raises(ValueError, match="complete sequence"):
        j.call("commit_attribution", dict(args, last_action="inspect item"))
    j.call("commit_attribution", args)
    assert j.verdict["unit_span"] == [0, len(HISTORY)]
    assert j.verdict["citations"][j.mapping["A"]][0].endswith("50")
    i, k = j.verdict["injection_span"]
    assert HISTORY[i:k] == END


def test_gap_is_permanent_and_preview_is_not_full(tmp_path):
    item = sample(tmp_path)
    item["case"]["A"]["gaps"] = ["Only first-step exposure verified"]
    j = Judge(item)
    lock = j.call("lock_decision", dict(a="A2", b="B2", reason="diff"))
    assert lock["permanent_gap"] and lock["allowed_labels"] == ["related", "insufficient"]
    response = j.call("get_injected_memory", dict(side="both", mode="overview"))
    assert response["rows"][0]["last_recorded_action"] == END and response["unread"] == 2
    assert j.call("get_injected_memory", dict(side="both", mode="full"))["unread"] == 0
    with pytest.raises(ValueError, match="Permanent"):
        j.call("commit_attribution", dict(label="unrelated", reason="different", alternative="x"))
    j.call("commit_attribution", dict(label="insufficient", reason="gap", alternative="different"))
    assert j.verdict["label"] == "insufficient"


def test_pilot_continues_after_timeout(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from judge_v9 import __main__ as v

    monkeypatch.setitem(
        sys.modules, "fcntl", SimpleNamespace(flock=lambda *a: None, LOCK_EX=1, LOCK_NB=2)
    )
    index = {}
    for cid in v.IDS:
        path = tmp_path / (cid + ".json")
        v.save(path, dict(id=cid))
        index[cid] = dict(
            hash=hashlib.sha256(path.read_bytes()).hexdigest(), target="test", baseline="old"
        )
    v.save(tmp_path / "index.json", index)
    seen = []

    def run(item, args, **kw):
        seen.append(item["id"])
        if len(seen) == 1:
            return dict(error="CLI timeout")
        return dict(verdict=dict(label="insufficient"))

    monkeypatch.setattr(v, "run", run)
    monkeypatch.setattr(sys, "argv", ["pilot", "smoke", "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="Saved failures"):
        v.main()
    assert seen == list(v.IDS)
    sys.argv.append("--retry-errors")
    v.main()
    assert seen == [*v.IDS, v.IDS[0]]
