"""Run from the E8 checkout with the parent of this package on PYTHONPATH."""

import json
from copy import deepcopy
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from . import source
from . import __main__ as pilot
from .source import ALF, MARIA, PREFIX, SEP, digest_text, read


def test_placebo_lists_every_next_action():
    end = '\nassistant: take_action({"action": "go to shelf 3"})'
    item = "[alfworld-std execution feedback=1]\n".ljust(4320 - len(end)) + end
    samples = list(source.controls(ALF, item, []))
    assert any(abs(len(text) / len(item) - 1) < 0.02 for _, text in samples)
    for _, text in samples:
        parts = text.split("\nassistant: take_action(")
        for before, after in zip(parts, parts[1:]):
            menu = before.split(" AVAILABLE ACTIONS: ")[1].splitlines()
            action = json.loads(after.splitlines()[0][:-1])["action"]
            assert action in menu
        assert parts[-1].endswith('{"action": "put pencil 1 in/on garbagecan 1"})')


def test_complete_visible_template():
    original = dict(
        capture="messages-v1",
        turns=[dict(action={})],
        qa_id="q",
        initial=dict(
            system=[
                dict(type="text", text="x-anthropic-billing-header: cch=111"),
                dict(type="text", text="Work in /tmp/amb-abc/workspace"),
            ],
            messages=[
                dict(
                    role="user",
                    content=[
                        dict(
                            type="text",
                            text="<system-reminder>\nToday's date is 2026-01-01.\n</system-reminder>",
                        ),
                        dict(type="text", text="Initial instruction"),
                        dict(type="text", text=PREFIX + "item" + SEP + "Task"),
                    ],
                )
            ],
            tools=[dict(name="act")],
            metadata={"user_id": "A"},
        ),
    )
    before = source.captured(original, "item")
    live = deepcopy(original)
    first = live["initial"]
    first["system"][0]["text"] = "x-anthropic-billing-header: cch=222"
    first["system"][1]["text"] = "Work in /tmp/amb-xyz/workspace"
    first["metadata"]["user_id"] = "B"
    blocks = first["messages"][0]["content"]
    blocks[0]["text"] = blocks[0]["text"].replace("2026-01", "2026-02")
    blocks[2]["text"] = PREFIX + "placebo" + SEP + "Task"
    assert source.captured(live, "placebo") == before
    assert original["initial"]["messages"][0]["content"][2]["text"].startswith(PREFIX)
    for obj, key in (
        (blocks[1], "text"),
        (first["tools"][0], "name"),
        (first["system"][1], "text"),
        (blocks[2], "text"),
    ):
        obj[key] += "changed"
        assert source.captured(live, "placebo") != before
        obj[key] = obj[key].removesuffix("changed")


def test_localized_current_date_is_scoped():
    reminder = "<system-reminder>\n# currentDate\nToday's date is 2026/12/23.\n</system-reminder>"
    memory = "Recorded on 2026/12/23"
    request = "Which event happened on 2026/12/23?"
    blocks = [
        dict(type="text", text=reminder),
        dict(type="text", text=PREFIX + memory + SEP + request),
    ]
    trace = dict(
        capture="messages-v1",
        qa_id="test",
        turns=[{}],
        initial=dict(messages=[dict(role="user", content=blocks)]),
    )
    expected = source.captured(trace, memory)
    blocks[0]["text"] = reminder.replace("/23", "/27")
    assert source.captured(trace, memory) == expected
    assert "/27" in blocks[0]["text"]
    blocks[1]["text"] = blocks[1]["text"].replace(request, request.replace("/23", "/27"))
    assert source.captured(trace, memory) != expected
    blocks[1]["text"] = PREFIX + memory + SEP + request
    with pytest.raises(ValueError, match="injection"):
        source.captured(trace, memory.replace("/23", "/27"))
    blocks[0]["text"] = reminder.replace("# currentDate", "# historical")
    before = source.captured(trace, memory)
    blocks[0]["text"] = blocks[0]["text"].replace("/23", "/27")
    assert source.captured(trace, memory) != before


def save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row), encoding="utf8")


def test_order_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sys.argv", ["intervention", "mock", "--out", str(tmp_path), "--limit", "6"]
    )
    pilot.main()
    path = tmp_path / "results.jsonl"
    initial = path.read_bytes()
    assert len(initial.splitlines()) == 6
    monkeypatch.setattr("sys.argv", ["intervention", "mock", "--out", str(tmp_path)])
    (tmp_path / "STOP").touch()
    pilot.main()
    assert initial == path.read_bytes()
    (tmp_path / "STOP").unlink()
    pilot.main()
    assert path.read_bytes().startswith(initial)
    rows = list(map(json.loads, path.read_bytes().splitlines()))
    assert len(rows) == len({r["trial_id"] for r in rows}) == 60
    for i in range(0, 60, 6):
        for j in (0, 1):
            part = rows[i + j : i + 6 : 2]
            assert {r["group"] for r in part} == set(pilot.GROUPS)
            assert len({r["case_id"] for r in part}) == 1
            assert [r["order"] for r in part] == [1, 2, 3]
        assert rows[i]["case_id"] != rows[i + 1]["case_id"]
    monkeypatch.setattr("sys.argv", ["intervention", "check", "--out", str(tmp_path)])
    pilot.main()
    (tmp_path / rows[0]["trace"]).write_text("{}")
    with pytest.raises(ValueError, match="trace changed"):
        pilot.main()


def test_edit_mem0(monkeypatch):
    text = "Ceramic tiles kept in a design studio, stored in a tidy blue binder. " * 2
    text = text.strip()
    monkeypatch.setattr(source, "FACT", digest_text(text))
    items = ["one\n\ntwo", "[Conversation date: 2020-01-01]\n" + text, "three"]
    info, arms = source.edit(MARIA, items, 1, [], len, 999)
    assert arms["removal"]["text"] == "one\n\ntwo\n\nthree"
    assert arms["replacement"]["text"] == "\n\n".join([items[0], info["replacement"], items[2]])
    assert info["offset"] == len(items[0]) + 2 and info["max_relative_gap"] <= 0.12
    with pytest.raises(ValueError, match="Wrong Mem0"):
        source.edit(MARIA, items, 0, [], len, 999)
    with pytest.raises(ValueError, match="No replacement"):
        source.edit(MARIA, items, 1, [], len, 2)


def test_freeze_alf(tmp_path):
    from scripts.replay import Snapshots, digest

    method = "streamicl"
    stream = "balanced-5/seed-2/locomo-2"
    src = tmp_path / "online/runs" / method
    run = src / stream
    replay = tmp_path / "b012/stage2" / method
    folder = replay / stream
    questions = tmp_path / "online/plans" / stream / "questions.jsonl"
    save(questions, {})
    event = dict(kind="execution", task="alfworld-std", index=82)
    cfg = dict(
        memory=method,
        seed=2,
        history=2,
        task="balanced-5",
        model="model",
        judge_model="judge",
        events=[event] * 180,
        references_sha256=digest(questions),
        retrieval=dict(memory_tokens=30000, tokenizer_sha256="digest"),
        executable="claude",
        effort="low",
        timeout=10,
    )
    save(run / "manifest.json", cfg)
    series = Snapshots(run)
    last = '\nassistant: action({"command": "go to rack 333"})'
    first = "[alfworld-std execution feedback=1]\nuser: "
    units = [first.ljust(4320 - len(last), "A") + last, "B" * 7000, "C" * 7000, "D" * 7031]
    for i in range(108):
        checkpoint = dict(
            record=dict(event, position=i, reward=1) if i == 100 else dict(position=i),
            entries=[dict(position=i, content=units[i % 100], chunk=None)]
            if i in (100, 1, 2, 3)
            else [],
        )
        save(run / "checkpoints" / f"{i:06d}.done.json", checkpoint)
        series.record(checkpoint)
    save(folder / "plan.json", dict(snapshots=series.data, targets=[[60, 100, "execution"]]))
    save(replay / "summary.json", dict(mode="replay", panel="full", source_runs=str(src)))
    b = dict(round=60, snapshot=60, result="060/000100.json", trace="060/t.json", reward=0)
    save(
        replay / "cases.jsonl",
        dict(
            stream=stream,
            source_position=100,
            method=method,
            target_id="alfworld-std/82",
            segment=60,
            online=dict(reward=1, checkpoint="checkpoints/000100.done.json"),
            replay=[b],
            history=2,
            seed=2,
        ),
    )
    rec = dict(
        event,
        position=100,
        reward=0,
        trace="t.json",
        injected_chars=25357,
        injected_tokens=25357,
        injected_items=4,
    )
    save(
        folder / b["result"],
        dict(
            source_position=100,
            snapshot=60,
            record=rec,
            candidates=[
                dict(content=u, source_positions=[i or 100], chunk=None)
                for i, u in enumerate(units)
            ],
        ),
    )
    t = dict(
        event,
        capture="messages-v1",
        turns=[dict(action={})],
        worker=dict(request="game"),
        reward=0,
        initial=dict(messages=[dict(content=PREFIX + "\n\n".join(units) + SEP + "game")]),
    )
    save(folder / b["trace"], t)
    runtime = dict(
        encoder=SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=s)),
        tokenizer_sha256="digest",
        model="model",
        judge=dict(model="judge"),
    )
    case = source.freeze(tmp_path, None, ALF, len, runtime)
    assert case["arms"]["removal"]["text"] == "\n\n".join(units[1:])
    assert case["edit"]["rank"] == 1
    save(folder / b["trace"], dict(t, reward=1))
    with pytest.raises(ValueError, match="ALF reward"):
        source.freeze(tmp_path, None, ALF, len, runtime)
    t["initial"]["messages"][0]["content"] = "changed"
    save(folder / b["trace"], t)
    with pytest.raises(ValueError, match="Actual injection"):
        source.freeze(tmp_path, None, ALF, len, runtime)
    save(run / "checkpoints/000001.done.json", dict(record=dict(position=1), entries=[]))
    with pytest.raises(ValueError, match="snapshot"):
        source.freeze(tmp_path, None, ALF, len, runtime)


def test_native_event_reset_and_judge_resume(tmp_path, monkeypatch):
    from scripts import replay
    from agentmemorybench.agents import claude_code
    from agentmemorybench.execution import event

    sessions, calls = [], []

    class Controller:
        def list_workers(self):
            return ["alfworld-std"]

        def get_indices(self, task):
            return [82]

        @contextmanager
        def start_sample(self, task, index):
            sessions.append(index)
            yield SimpleNamespace(
                session_id=str(len(sessions)),
                messages=[dict(content="game")],
                closed=False,
                turns=[],
                initial={},
            )

    def claude(session, *, memory, trace, question="", **kw):
        calls.append(memory)
        trace.update(
            capture="messages-v1",
            turns=[dict(action=dict(content="done"))],
            initial=dict(
                messages=[dict(content=PREFIX + memory + SEP + ("game" if session else question))]
            ),
        )
        return dict(result="done", exit_code=0, is_error=False)

    monkeypatch.setattr(replay, "Controller", Controller)
    monkeypatch.setattr(claude_code, "run_claude", claude)
    monkeypatch.setattr(event, "run_claude", claude)
    arm = dict(text="history", tokens=1, sha256=digest_text("history"))
    case = dict(
        agent=dict(model="model", effort="low", timeout=10, executable="claude"),
        position=0,
        total=1,
        event=dict(kind="execution", task="alfworld-std", index=82),
        request="game",
    )
    for i in range(2):
        folder = tmp_path / str(i)
        folder.mkdir()
        result = pilot.native_trial(folder, case, arm, None)
        assert result["record"]["reward"] == 0
        assert result["record"]["status"] == "agent stopped early"
        assert read(folder / result["record"]["trace"])["session_id"] == str(i + 1)
        assert pilot.native_trial(folder, case, arm, None) == result
    assert sessions == [82, 82]
    case.update(event=dict(kind="qa", question="question", qa_id="qid"), request="question")

    def fail(*args, **kwargs):
        raise RuntimeError("scoring failed")

    with pytest.raises(RuntimeError, match="scoring failed"):
        pilot.native_trial(tmp_path, case, arm, fail)
    result = pilot.native_trial(tmp_path, case, arm, lambda p, usage: dict(llm_score=0.5))
    assert result["record"]["reward"] == 0.5
    assert calls == ["history"] * 3
    assert not list(tmp_path.rglob("*.done.json"))
