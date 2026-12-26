"""Synthetic records built with AMB's own packer and V8 evidence reader."""

from dataclasses import asdict
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest
from agentmemorybench.memories.base import MemoryItem
from agentmemorybench.memories.budget import pack_memory
from judge_v8.evidence import pair
from judge_v9.verified import check_receipts, recover, upgrade
from scripts.replay_flip_audit import PREFIX, SEP, read


class CharEncoder:
    def encode(self, text, **kwargs):
        return SimpleNamespace(
            ids=list(text), offsets=[(i, i + 1) for i in range(len(text))]
        )


def pack(data, budget=200, recent=False):
    rec = {"position": 10}
    payload = pack_memory(data, CharEncoder(), budget, rec, recent=recent)
    return payload, json.loads(
        json.dumps(dict(record=rec, candidates=[asdict(x) for x in data]))
    )


def save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row), encoding="utf8")


@pytest.mark.parametrize("method", ["mem0", "reme", "everos"])
def test_first_count(method):
    for texts, ambiguous in [
        (["a\n\nx", "b"], True),
        (["a\n", "b"], True),
        (["a", "b"], False),
        (["a\n\nb"], False),
    ]:
        payload, row = pack([MemoryItem(x) for x in texts])
        parts, source = recover(method, payload, row, None, True)
        if ambiguous:
            assert source == "ambiguous_separators" and parts[0]["unit"] == "unsplit"
        else:
            assert [e["text"] for e in parts] == texts
        parts, _ = recover(method, payload, row, None, False)
        assert [e["text"] for e in parts] == texts


def test_ace_is_one_book(tmp_path):
    text = "## a\n[c-123] helpful=1 harmful=0 :: a\n\n## example\n\nx"
    payload, row = pack([MemoryItem(text, (3,))], 51)
    save(tmp_path / "playbook/000009.json", dict(state=dict(positions=[3], text=text)))
    for online in (True, False):
        parts, _ = recover("ace", payload, row, tmp_path, online)
        assert len(parts) == 1 and parts[0]["text"] == payload and parts[0]["partial"]


@pytest.mark.parametrize("method", ["streamicl", "chunk-rag", "recent-context"])
def test_first_boundaries(tmp_path, method):
    data = [MemoryItem("早\n\n期", (1,), chunk=1), MemoryItem("later", (3,), chunk=2)]
    for x in data:
        p = x.source_positions[0]
        save(
            tmp_path / f"checkpoints/{p:06}.done.json",
            dict(
                record=dict(position=p),
                entries=[dict(position=p, content=x.content, chunk=x.chunk)],
            ),
        )
    for budget in (3, 5, 6, 8, 30):
        payload, row = pack(data, budget, method == "recent-context")
        first, _ = recover(method, payload, row, tmp_path, True)
        replay, _ = recover(method, payload, row, tmp_path, False)
        assert first == replay
        assert all(payload.startswith(e["text"], e["offset"]) for e in first)


def test_awm_many_workflows(tmp_path):
    group = (1, 2, 3, 5, 7)
    entries = [
        dict(position=7, positions=group, content=t, chunk=None)
        for t in ("workflow two", "workflow one\n\nstep 2", "hidden")
    ]
    save(
        tmp_path / "checkpoints/000007.done.json",
        dict(record=dict(position=7), entries=entries),
    )
    items = [MemoryItem(entries[i]["content"], group) for i in (1, 0, 2)]
    payload, row = pack(items, 35)
    parts, _ = recover("awm", payload, row, tmp_path, True)
    assert [e["text"] for e in parts] == [x.content for x in items[:2]]
    payload, row = pack(items, 8)
    assert recover("awm", payload, row, tmp_path, True)[1] == "ambiguous_workflows"
    with pytest.raises(ValueError, match="source text"):
        recover("awm", "X" + payload[1:], row, tmp_path, True)


def test_replay_provenance():
    payload, row = pack([MemoryItem("历史", (11,))])
    assert recover("mem0", payload, row, None, False)[0][0]["text"] == payload
    with pytest.raises(ValueError, match="nonhistorical"):
        recover("mem0", payload, row, None, True)
    row["candidates"][0]["source_positions"] = [12]
    with pytest.raises(ValueError, match="provenance"):
        recover("mem0", payload, row, None, False)


def qa_fixture(tmp_path, method):
    src, root = tmp_path / "first", tmp_path / method
    save(root / "s/plan.json", {"snapshots": {"points": {"040": {"completed": 15}}}})
    case = dict(
        method=method,
        stream="s",
        kind="qa",
        target_id="test",
        source_position=10,
        segment=40,
        online=dict(reward=1, checkpoint="ck", trace="tr"),
        replay=[
            dict(reward=0, round=40, snapshot=40, result="040/res", trace="040/tr")
        ],
    )
    first = {}
    for online in (True, False):
        folder = src / "s" if online else root / "s/040"
        payload, row = pack(
            [MemoryItem("A\n\nB", (3,)), MemoryItem("last"), MemoryItem("hidden")], 10
        )
        if method == "xskill":
            payload, row = "", dict(record=dict(position=10), candidates=[])
        rec = row["record"]
        rec.update(qa_id="test", trace="tr", reward=int(online), cli=dict(result="yes"))
        prompt = PREFIX + payload + SEP + "task" if payload else "task"
        turns = [dict(action=dict(role="assistant", content="yes"))]
        if method == "xskill" and not online:
            call = dict(
                type="tool_use", id="key", name="Skill", input=dict(skill="example")
            )
            receipt = dict(type="tool_result", tool_use_id="key", content="ok")
            body = dict(type="text", text="Base directory for this skill: path\nbody")
            turns.insert(
                0,
                dict(
                    action=dict(role="assistant", content=[call]),
                    response=dict(
                        messages=[dict(role="user", content=[receipt, body])]
                    ),
                ),
            )
        trace = dict(
            capture="messages-v1",
            qa_id="test",
            turns=turns,
            initial=dict(messages=[dict(role="user", content=prompt)]),
        )
        if online:
            row.pop("candidates")
            if method == "streamicl":
                case["online"]["trace"] = None
                rec.pop("trace")
                rec.pop("injected_chars")
                payload, packed = pack([MemoryItem("A\n\nB", (3,))])
                rec.update(packed["record"])
                rec.pop("injected_chars")
                save(
                    folder / "checkpoints/000003.done.json",
                    dict(
                        record=dict(position=3),
                        entries=[dict(position=3, content=payload, chunk=None)],
                    ),
                )
                first[method, "s", 10] = dict(
                    first_check="reconstructed",
                    target="test",
                    rewards=[1, 0],
                    mark=40,
                    injected_tokens=rec["injected_tokens"],
                    sha256=sha256(payload.encode()).hexdigest(),
                    question="task",
                    memory=payload,
                    answer="yes",
                )
            save(folder / "ck", row)
        else:
            row.update(snapshot=40, source_position=10, online=1, segment=40)
            save(folder / "res", row)
        save(folder / "tr", trace)
    item = pair(case, case["online"], case["replay"][0], src, root, first)
    assert "case" in item
    return item, case, src, root, first


@pytest.mark.parametrize("method", ["mem0", "streamicl", "xskill"])
def test_complete_upgrade(tmp_path, method):
    item = upgrade(*qa_fixture(tmp_path, method))
    b = item["meta"]["boundaries"]
    assert "hidden" not in str(item)
    if method == "xskill":
        assert b["A"]["items"] == 0 and b["B"]["units"] == ["skill"]
        assert item["case"]["B"]["events"][1]["visible_steps"] == [2]
    else:
        assert b["B"]["items"] == 2 and b["B"]["fragments"] == 3
        assert b["A"]["units"] == (["unsplit"] if method == "mem0" else ["item"])
        assert item["case"]["B"]["events"][0]["text"] == "A\n\nB"


@pytest.mark.parametrize(
    "drift", ["visible", "answer", "snapshot", "selector", "skill"]
)
def test_fail_closed(tmp_path, drift):
    item, case, src, root, first = qa_fixture(
        tmp_path, "xskill" if drift == "skill" else "mem0"
    )
    events = item["case"]["B"]["events"]
    if drift == "visible":
        events[0]["visible_steps"].append(2)
    elif drift == "answer":
        events[-1]["text"] = "changed"
    elif drift == "skill":
        path = root / "s/040/tr"
        t = read(path)
        t["turns"][0]["response"]["messages"][0]["content"].reverse()
        save(path, t)
    else:
        path = root / "s/040/res"
        row = read(path)
        if drift == "snapshot":
            row["snapshot"] = 60
        else:
            row["record"]["retrieval"][0]["injected"] = False
        save(path, row)
    with pytest.raises(ValueError):
        upgrade(item, case, src, root, first)
    assert "boundaries" not in item["meta"]


def test_receipts():
    event = dict(step=1, kind="observation", text="real")
    run = dict(
        events=[dict(step=1, kind="action"), event, dict(kind="observation", step=2)]
    )
    call = dict(type="tool_use", id="a", name="take_action")
    trace = dict(turns=[dict(action=dict(content=[call])), {}])
    receipt = dict(type="tool_result", tool_use_id="a", content="fake")
    requests = [{}, dict(messages=[dict(role="user", content=[receipt])])]
    with pytest.raises(ValueError, match="model receipt"):
        check_receipts(run, trace, requests)
    receipt["content"] = "real"
    check_receipts(run, trace, requests)
    assert event["origin"] == "verified_tool_receipt"


def test_snapshot_cutoff(tmp_path):
    args = qa_fixture(tmp_path, "mem0")
    save(args[3] / "s/plan.json", {"snapshots": {"points": {"040": {"completed": 10}}}})
    with pytest.raises(ValueError, match="snapshot cutoff"):
        upgrade(*args)


def test_v8_frozen_digest(tmp_path, monkeypatch):
    from judge_v9 import check_pilots

    item, case, src, root, first = qa_fixture(tmp_path, "mem0")
    monkeypatch.setattr(check_pilots, "panel", lambda _: (src, [case]))
    path = tmp_path / "v8" / "mem0" / (item["id"] + ".json")
    save(path, item)
    save(
        path.parent / "panel.json",
        dict(items=[dict(id=item["id"], digest=sha256(path.read_bytes()).hexdigest())]),
    )
    args = root, tmp_path / "v8", first, "mem0", "s", 10
    upgraded, _ = check_pilots.crosswalk(*args)
    assert upgraded["id"] == item["id"] and "boundaries" in upgraded["meta"]
    save(path, {"id": "other"})
    with pytest.raises(ValueError, match="digest mismatch"):
        check_pilots.crosswalk(*args)


def test_legacy_to_replay_execution(tmp_path):
    _, case, src, root, first = qa_fixture(tmp_path, "streamicl")
    case.update(target_id="alfworld-std/82", kind="execution")
    case["online"]["trace"] = "tr"
    first["streamicl", "s", 10].update(trace="tr", target=case["target_id"])
    for online in (True, False):
        folder = src / "s" if online else root / "s/040"
        record_path = folder / ("ck" if online else "res")
        row = read(record_path)
        row["record"].update(task="alfworld-std", index=82, trace="tr")
        save(record_path, row)
        w = dict(
            action=dict(
                tool_calls=[dict(function=dict(name="take_action", arguments="{}"))]
            ),
            response=dict(finish=True, reward=int(online), status="completed"),
        )
        trace = read(folder / "tr")
        if online:
            trace = dict(initial=dict(messages=[dict(content="task")]), turns=[w])
        else:
            trace.update(
                worker=dict(request="task", turns=[w]),
                turns=[
                    dict(
                        action=dict(
                            content=[
                                dict(
                                    type="tool_use",
                                    id="a",
                                    name="mcp__amb__take_action",
                                    input={},
                                )
                            ]
                        )
                    )
                ],
            )
        trace.update(
            task="alfworld-std", index=82, reward=int(online), status="completed"
        )
        save(folder / "tr", trace)
    item = pair(case, case["online"], case["replay"][0], src, root, first)
    upgraded = upgrade(item, case, src, root, first)
    assert upgraded["meta"]["boundaries"]["A"]["reconstructed"]
    assert upgraded["case"]["A"]["events"][0]["visible_steps"] == [1]
