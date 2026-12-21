"""Batch compatibility and a native skill bank without retrieval dependencies."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agentmemorybench import batch, runner
from agentmemorybench.execution import event
from agentmemorybench.memories.registry import METHODS, Method, settings_for


@pytest.mark.parametrize("role", ["ReMe", "XSkill"])
def test_local_memory_key(monkeypatch, role):
    from agentmemorybench import siliconflow

    monkeypatch.setenv(siliconflow.key_name(role), "")
    monkeypatch.setenv(role.upper() + "_SILICONFLOW_API_KEY", "old-cloud-key")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "judge-key")
    monkeypatch.setattr(siliconflow, "getpass", lambda prompt: "")
    assert siliconflow.api_key(role) == "local"
    assert siliconflow.api_key("Judge") == "judge-key"
    monkeypatch.setenv(siliconflow.key_name(role), "private-token")
    assert siliconflow.api_key(role) == "private-token"
    assert "private-token" not in siliconflow.redact("private-token")


def test_xskill_learning_budget(tmp_path):
    options = settings_for("xskill", None, 16384, "local")["xskill"]
    assert options["protocol"] == "xskill-native-online-v12"
    assert (
        options["tool_call_limit"]
        == options["llm_call_limit"]
        == {"split": 32, "cluster": 20, "edit": 64}
    )
    assert options["threshold"] == 10
    args = SimpleNamespace(
        memory=["xskill"], tokenizer=None, memory_tokens=16384, embedding_backend="local"
    )
    batch.freeze_methods(tmp_path, {}, args)
    saved = json.loads((tmp_path / "methods.json").read_bytes())
    saved["xskill"]["settings"]["xskill"]["tool_call_limit"]["edit"] = 20
    (tmp_path / "methods.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Memory settings"):
        batch.freeze_methods(tmp_path, {}, args)


def test_legacy_batch_binds_tokenizer_before_starting_new_streams(tmp_path):
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(b"original")
    args = SimpleNamespace(
        memory=["streamicl"], tokenizer=tokenizer, memory_tokens=16384, embedding_backend="local"
    )
    jobs = {"streamicl/old": ("old", "streamicl"), "streamicl/new": ("new", "streamicl")}
    old = tmp_path / "runs/streamicl/old"
    old.mkdir(parents=True)
    config = settings_for("streamicl", tokenizer, 16384, "local")
    (old / "manifest.json").write_text(json.dumps({"events": [], **config}))
    (old / "cost.json").write_text("{}")
    tokenizer.write_bytes(b"changed")
    with pytest.raises(ValueError, match="incompatible retrieval"):
        batch.freeze_methods(tmp_path, jobs, args)
    assert not (tmp_path / "methods.json").exists()
    tokenizer.write_bytes(b"original")
    batch.freeze_methods(tmp_path, jobs, args)
    assert json.loads((tmp_path / "methods.json").read_text()) == {
        "streamicl": {"access": "retrieval", "settings": config}
    }
    args.jobs = 7
    batch.freeze_methods(tmp_path, jobs, args)
    tokenizer.write_bytes(b"changed")
    with pytest.raises(ValueError, match="tokenizer changed"):
        batch.freeze_methods(tmp_path, jobs, args)


def test_skill_only_bank(tmp_path, monkeypatch):
    bank = SimpleNamespace(skills_dir=tmp_path / "skills", update=Mock())
    monkeypatch.setitem(METHODS, "test-skills", Method("skill", lambda ctx: nullcontext(bank)))
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            dict(
                task="db",
                seed=1,
                history=0,
                events=[
                    dict(kind="qa", question="Q", qa_id="1"),
                    dict(kind="execution", task="dbbench-std", index=0),
                ],
            )
        )
    )

    def answer(*args, **kwargs):
        assert not kwargs["memory"] and kwargs["skills_dir"] == bank.skills_dir
        assert kwargs["native_log"].suffix == ".jsonl"
        return dict(result="answer", exit_code=0, is_error=False)

    def execute(controller, index, directory, **kw):
        assert kw["skills_dir"] == bank.skills_dir and not kw["memory"]
        path = directory / "db.json"
        path.write_text(
            json.dumps(
                dict(
                    initial=dict(messages=[dict(role="user", content="db")]),
                    turns=[],
                    cli={},
                    status="completed",
                    reward=1,
                )
            )
        )
        return path

    monkeypatch.setattr(event, "run_claude", answer)
    monkeypatch.setattr(event, "run_episode", execute)
    run = runner.run_stream(plan, tmp_path, None, memory="test-skills", model="stub")
    assert bank.update.call_count == 2
    assert [c.args[0].native_log.suffix for c in bank.update.call_args_list] == [".jsonl", ".jsonl"]
    assert json.loads((run / "cost.json").read_text())["total"]["search_calls"] == 0
