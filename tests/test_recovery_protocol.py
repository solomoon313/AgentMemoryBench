import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agentmemorybench import protocol, runner
from agentmemorybench.checkpoints import load_completed
from agentmemorybench.evaluation.efficiency import TOKEN_FIELDS, agent_usage
from agentmemorybench.execution import event
from agentmemorybench.memories.registry import settings_for
from agentmemorybench.memories.xskill.memory import METRICS, XSkill
from agentmemorybench.memories.xskill.trajectory import recover_from_proxy
from scripts.audit_tokens import audit_stream


def test_start_error_records_empty_turns(tmp_path):
    controller = Mock()
    controller.list_workers.return_value = {"os-std": {}}
    controller.get_indices.return_value = [53]
    controller.start_sample.side_effect = RuntimeError("HTTP 500")
    with pytest.raises(RuntimeError, match="HTTP 500"):
        event.run_episode(controller, 53, tmp_path, task="os-std", model="test")
    trace = json.loads(next(tmp_path.glob("os-std-53-*.json")).read_bytes())
    assert trace["turns"] == [] and "reward" not in trace


def test_resume_os53_after_start_failures(tmp_path, monkeypatch):
    task = dict(kind="execution", task="os-std", index=53)
    plan = tmp_path / "manifest.json"
    plan.write_text(json.dumps(dict(task="balanced-5", history=9, seed=3, events=[task])))
    root = tmp_path / "run"
    traces = root / "traces"
    traces.mkdir(parents=True)
    failure = "/start_sample returned HTTP 500: failed to start sample"
    raw = json.dumps(dict(task="os-std", index=53, model="test", elapsed_s=240, error=failure))
    old = [traces / f"os-std-53-{i}.json" for i in range(6)]
    for path in old:
        path.write_text(raw)

    def execute(controller, index, directory, **kwargs):
        assert index == 53 and kwargs["task"] == "os-std"
        path = directory / "os-std-53-100.json"
        path.write_text(
            json.dumps(
                dict(
                    **task,
                    model="test",
                    status="completed",
                    reward=1,
                    elapsed_s=2,
                    cli={},
                    initial=dict(messages=[dict(role="user", content="task")]),
                    turns=[
                        dict(
                            action=dict(role="assistant", content="answer"),
                            response=dict(finish=True, status="completed", reward=1),
                        )
                    ],
                )
            )
        )
        return path

    episode = Mock(side_effect=execute)
    monkeypatch.setattr(event, "run_episode", episode)
    runner.run_stream(plan, tmp_path, None, model="test", memory="none", resume_dir=root)
    episode.assert_called_once()
    record = json.loads((root / "checkpoints/000000.done.json").read_bytes())["record"]
    assert record["index"] == 53 and record["reward"] == 1
    assert event.terminal_trace(root, task, "test")[0].name == "os-std-53-100.json"
    assert all(path.read_text() == raw for path in old)


@pytest.mark.parametrize("steps", [0, 1])
def test_resume_early_exit(tmp_path, monkeypatch, steps):
    task = dict(kind="execution", task="dbbench-std", index=1)
    plan = tmp_path / "manifest.json"
    plan.write_text(json.dumps(dict(task="db", history=6, seed=1, events=[task])))
    root = tmp_path / "run"
    (root / "traces").mkdir(parents=True)
    trace = dict(
        **task,
        model="test",
        elapsed_s=1,
        status="agent stopped early",
        reward=0,
        cli=dict(exit_code=0, is_error=False),
        initial=dict(messages=[dict(role="user", content="task")]),
        turns=[dict(action=dict(role="assistant", content="step"), response=dict(finish=False))]
        * steps,
    )
    path = root / "traces/dbbench-std-1-100.json"
    path.write_text(json.dumps(trace))
    monkeypatch.setattr(event, "run_episode", lambda *a, **kw: pytest.fail("unexpected replay"))
    settings = dict(memory="none", model="test", resume_dir=root)
    runner.run_stream(plan, tmp_path, None, **settings)
    record = json.loads((root / "checkpoints/000000.done.json").read_bytes())["record"]
    assert (
        record["restored_terminal_trace"] and record["reward"] == 0 and record["actions"] == steps
    )
    trace["cli"]["is_error"] = True
    path.write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="Inconsistent early exit"):
        event.terminal_trace(root, task, "test")


@pytest.mark.parametrize("method", ["streamicl", "ace"])
def test_relocated_tokenizer_requires_same_hash(tmp_path, method):
    def spec(name, content):
        path = tmp_path / name
        path.write_bytes(content)
        return dict(
            memory=method,
            judge=False,
            tokenizer=str(path),
            **settings_for(method, path, 16384, "local"),
        )

    original = spec("old", b"same")
    load_completed(tmp_path, original, None, True)
    assert load_completed(tmp_path, spec("new", b"same"), None, True) == []
    assert json.loads((tmp_path / "manifest.json").read_bytes()) == original
    with pytest.raises(ValueError, match="Different plan"):
        load_completed(tmp_path, spec("new", b"different"), None, True)


def test_matched_protocol(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "batch.json").write_text("{}")
    args = SimpleNamespace(memory=["none"], url="http://localhost:5038/api")
    values = {"ps": "os", "inspect": "/os os:1.3 sha256:abc", "--version": "2.1.143"}
    monkeypatch.setattr(protocol, "probe", lambda program, op, *rest: values[op])
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    protocol.freeze_protocol(legacy, args, source)
    assert (
        "qa_max_turns" in json.loads((legacy / "protocol.json").read_bytes())["source_unverified"]
    )
    protocol.freeze_protocol(source, args)
    args.memory = ["xskill"]
    for field in ("docker_images", "claude_version", "prompt_builder_sha256", "qa_max_turns"):
        reference = source / "protocol.json"
        original = reference.read_bytes()
        reference.write_text(json.dumps({**json.loads(original), field: "different"}))
        with pytest.raises(ValueError, match=field):
            protocol.freeze_protocol(tmp_path, args, source)
        assert not (tmp_path / "protocol.json").exists()
        reference.write_bytes(original)
    protocol.freeze_protocol(tmp_path, args, source)
    saved = json.loads((tmp_path / "protocol.json").read_bytes())
    assert saved["source_unverified"] == [] and saved["builtin_tools"] == {"xskill": ["Skill"]}


@pytest.mark.parametrize("published", [False, True])
def test_xskill_resume_missing_native_log(tmp_path, monkeypatch, published):
    restore = XSkill._restore

    def restore_skills(bank, count):
        restore(bank, count)
        if published:
            skill = bank.skills_dir / "sort"
            skill.mkdir(exist_ok=True)
            (skill / "SKILL.md").write_text("Use ORDER BY")

    monkeypatch.setattr(XSkill, "_restore", restore_skills)
    monkeypatch.setenv("XSKILL_VLLM_API_KEY", "stub")
    plan = tmp_path / "manifest.json"
    task = dict(kind="execution", task="dbbench-std", index=0)
    plan.write_text(json.dumps(dict(task="db", seed=1, history=6, events=[task])))
    (tmp_path / "questions.jsonl").write_text("")
    root = tmp_path / "run"
    path = root / "traces/episode.json"
    call = dict(type="tool_use", name="Skill", id="c", input=dict(skill="sort"))
    receipt = dict(type="tool_result", tool_use_id="c", content="Launching skill")
    body = dict(type="text", text="Base directory for this skill: /sort\nUse ORDER BY")
    first = dict(
        http_status=200,
        action=dict(role="assistant", content=[call]),
        stop_reason="tool_use",
        response=dict(messages=[dict(role="user", content=[receipt, body])]),
    )
    last = dict(
        http_status=200,
        action=dict(role="assistant", content=[dict(type="text", text="done")]),
        stop_reason="end_turn",
    )
    trace = dict(
        capture="messages-v1",
        initial=dict(model="test"),
        worker=dict(request="Sort rows", turns=[], reference="PRIVATE"),
        turns=[first, last],
        cli={},
        status="completed",
        reward=1,
    )

    def execute(*a, **kw):
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(trace))
        return path

    episode = Mock(side_effect=execute)
    monkeypatch.setattr(event, "run_episode", episode)
    settings = dict(memory="xskill", model="test", resume_dir=root, retries=0)

    def learn(bank, name):
        metrics = dict.fromkeys(METRICS, 0)
        metrics.update(split_calls=1, split_tokens=17)
        info = dict(tokens=[[15, 2]], published=[], metrics=metrics)
        (bank.root / "main.json").write_text("[]")
        (bank.root / "result.json").write_text(json.dumps(info))
        return info

    with monkeypatch.context() as patch:
        patch.setattr(XSkill, "update", Mock(side_effect=RuntimeError("interrupted")))
        with pytest.raises(RuntimeError, match="interrupted"):
            runner.run_stream(plan, tmp_path, None, **settings)
    assert (root / "checkpoints/000000.ready.json").exists()
    monkeypatch.setattr(XSkill, "_learn", learn)
    runner.run_stream(plan, tmp_path, None, **settings)
    episode.assert_called_once()
    cost = json.loads((root / "cost.json").read_bytes())["total"]
    assert cost["split_tokens"] == cost["memory_llm_tokens"] == 17
    meta = json.loads((root / "xskill/traj_000000.json").read_bytes())
    assert meta["source"] == "messages-v1" and meta["used_skills"] == ["sort"]
    md = (root / "xskill/traj_000000.md").read_text(encoding="utf8")
    assert "PRIVATE" not in md and "Sort rows" in md
    assert ("Use ORDER BY" in md) == published
    assert meta["skill_calls"][0].get("body_filtered", False) == (not published)
    assert not path.with_suffix(".jsonl").exists()
    for contents in [[], [receipt], [body]]:
        first["response"]["messages"][0]["content"] = contents
        path.write_text(json.dumps(trace))
        with pytest.raises(ValueError):
            recover_from_proxy(path, "Sort rows")


def test_usage_sources_and_legacy_audit(tmp_path):
    complete = dict.fromkeys(TOKEN_FIELDS, 1)
    cli = dict(
        usage={"input_tokens": 2}, modelUsage={"model": dict.fromkeys(TOKEN_FIELDS.values(), 3)}
    )
    assert agent_usage(cli) == (dict.fromkeys(TOKEN_FIELDS, 3), "modelUsage")
    assert agent_usage(dict(cli, usage=complete)) == (complete, "cli")
    path = tmp_path / "test.json"
    turn = dict(http_status=200, usage=complete)
    path.write_text(json.dumps(dict(capture="messages-v1", turns=[turn, turn])))
    assert agent_usage({}, path) == (dict.fromkeys(TOKEN_FIELDS, 2), "proxy")
    rows = [
        dict(kind="session"),
        dict(kind="qa", cost=dict(agent_tokens=None)),
        dict(kind="execution", cost={}, trace=path.name),
    ]
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, rows)))
    assert audit_stream(tmp_path) == dict(
        targets=2, known_agent_tokens=8, agent_tokens_covered=1, agent_token_coverage=0.5
    )
    path.write_text(json.dumps(dict(capture="messages-v1", turns=[turn, dict(http_status=500)])))
    assert audit_stream(tmp_path)["known_agent_tokens"] is None


def test_protocol_legacy_and_drift(tmp_path, monkeypatch):
    (tmp_path / "runs").mkdir()
    args = SimpleNamespace(memory=["none", "xskill"], url="http://localhost:5038/api")
    values = {"ps": "os", "inspect": "/os os:1.3 sha256:abc", "--version": "2.1.143"}
    monkeypatch.setattr(protocol, "probe", lambda program, op, *rest: values[op])
    protocol.freeze_protocol(tmp_path, args)
    protocol.freeze_protocol(tmp_path, args)
    saved = json.loads((tmp_path / "protocol.json").read_bytes())
    assert saved["previous_runs_unverified"] and saved["qa_max_turns"] is None
    assert saved["builtin_tools"] == {"none": [], "xskill": ["Skill"]}
    for key in values:
        if key == "ps":
            continue
        with monkeypatch.context() as patch:
            patch.setitem(values, key, values[key] + "changed")
            with pytest.raises(ValueError, match="Protocol mismatch"):
                protocol.freeze_protocol(tmp_path, args)
