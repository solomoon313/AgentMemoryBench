"""Real XSkill + Agno with scripted OpenAI completions, no paid provider."""

import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from threading import BoundedSemaphore
from types import SimpleNamespace

import pytest

from agentmemorybench import siliconflow
from agentmemorybench.memories.base import MemoryEvent, MemoryUsage
from agentmemorybench.memories.xskill.memory import XSkill
from agentmemorybench.services import MEMORY


def scripted_worker():
    import re

    import openai
    from openai.types.chat import ChatCompletion

    from agentmemorybench.memories.xskill import learn

    assert Path(learn.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])

    def create(self, **kwargs):
        assert kwargs["model"] == MEMORY.get("model", "test-agent")
        body = kwargs["extra_body"]
        if MEMORY.get("provider", "vllm") == "vllm":
            body = body["chat_template_kwargs"]
        assert body["enable_thinking"] is False
        tools = [t["function"]["name"] for t in kwargs.get("tools", [])]
        msgs = kwargs["messages"]
        n = sum(m["role"] == "tool" for m in msgs)
        prompt = str(msgs)
        if "new_skill_folder" in tools:
            assert "2-3 句英文" in prompt and "2-3 句中文" not in prompt
        if "write_file" in tools and "submit_atom" not in tools:
            assert "整个 description 字段只用英文撰写" in prompt
        repeat = os.getenv("AMB_TEST_REPEAT") and "submit_atom" in tools
        if not repeat and tools and n and "error:" in str(msgs[-1].get("content", ""))[:60]:
            print(str(msgs[-1])[:320], file=sys.stderr)
        slug = "sql-extrema"
        if not tools:
            assert n == 32 and os.getenv("AMB_TEST_REPEAT")
            actions = []
        elif "submit_atom" in tools:
            line = int(re.search(r"\[line:(\d+)\]", prompt)[1])
            actions = [
                (
                    "submit_atom",
                    dict(
                        start_line=line,
                        intent="Find earliest titles",
                        summary="Use SQL MIN to preserve ties.",
                        ux_score=8,
                        used_skills=[],
                        tags=["sql", "min", "ties"],
                    ),
                )
            ]
            if repeat:
                actions *= 36
            elif sys.argv[2] == "traj_000001":
                actions = [("look", dict(line=line, after=i)) for i in range(23)] + actions
        elif "add_task_to_skill" in tools:
            atom = re.search(r"atom_traj_\d+_\d+", prompt)[0]
            actions = []
            if sys.argv[2] == "traj_000001":
                actions.extend(
                    [
                        ("skill_read", dict(skill_name="missing")),
                        ("skill_read", dict(skill_name=slug)),
                    ]
                )
                if n == 1:
                    feedback = msgs[-1]["content"]
                    assert (
                        "error: skill missing not found. Existing skills: sql-extrema." in feedback
                    )
                    assert "new_skill_folder" in feedback and "add_task_to_skill" in feedback
                if n == 2:
                    assert "description: Preserve tied SQL rows." in msgs[-1]["content"]
                    assert "state: baby" in msgs[-1]["content"]
            if sys.argv[2] == "traj_000000":
                actions.append(
                    (
                        "new_skill_folder",
                        dict(skill_name=slug, description="Preserve tied SQL rows."),
                    )
                )
            actions.append(
                (
                    "add_task_to_skill",
                    dict(
                        skill_name=slug,
                        atom_id=atom,
                        weightscore=6 if sys.argv[2] != "traj_000002" else 10,
                    ),
                )
            )
        else:
            path = str(Path(sys.argv[1]) / "skills" / slug / "SKILL.md")
            text = (
                "---\nname: sql-extrema\ndescription: Find tied SQL rows.\n---\nUse MIN. "
                + sys.argv[2]
            )
            commit = "commit_baby" if "commit_baby" in tools else "commit_to_staging"
            actions = [
                ("write_file", dict(path=path, content=text)),
                (commit, dict(skill_name=slug, message="SQL update")),
            ]
            if sys.argv[2] == "traj_000002":
                # v7 exhausted the edit budget on reads before the first write.
                actions = [("read_file", dict(path=path))] * 20 + actions
        message = dict(role="assistant", content="Done")
        if n < len(actions):
            name, args = actions[n]
            assert name in tools, tools
            message = dict(
                role="assistant",
                tool_calls=[
                    dict(
                        id=f"call_{n}",
                        type="function",
                        function=dict(name=name, arguments=json.dumps(args)),
                    )
                ],
            )
        return ChatCompletion.model_validate(
            dict(
                id="chatcmpl-local",
                created=1,
                model=kwargs["model"],
                object="chat.completion",
                choices=[
                    dict(
                        index=0,
                        message=message,
                        finish_reason="tool_calls" if "tool_calls" in message else "stop",
                    )
                ],
                usage=dict(prompt_tokens=10, completion_tokens=3, total_tokens=13),
            )
        )

    openai.resources.chat.completions.Completions.create = create
    learn.main()


def test_edit_budget_separates_length_from_forced_final():
    from agentmemorybench.memories.xskill.learn import METRICS, record_call

    metrics = dict.fromkeys(METRICS, 0)
    record_call(metrics, dict(stage="edit", tokens=[101, 4096], finish="tool_calls", final=False))
    record_call(metrics, dict(stage="edit", tokens=[102, 2], finish="length", final=True))
    assert metrics["edit_calls"] == 2 and metrics["edit_tokens"] == 4301
    assert metrics["edit_output_cap"] == metrics["edit_forced_finals"] == 1
    assert metrics["edit_length_finishes"] == 1
    record_call(metrics, dict(stage="edit", tokens=[None, None], finish="stop", final=False))
    assert metrics["edit_tokens"] is None and metrics["edit_output_cap"] is None


def test_stop_only_after_accepted_last_boundary(tmp_path):
    pytest.importorskip("xskill")
    from agno.tools.function import FunctionCall
    from xskill.agents.agent_tools import make_task_agent_tools
    from xskill.agents.task_agent import _extract_user_blocks
    from agentmemorybench.memories.xskill.learn import stop_at_last_boundary

    path = tmp_path / "multi.md"
    path.write_text("## User\nBuild a table.\n\n## User\nFind the oldest row.\n")
    lines = path.read_text().splitlines(keepends=True)
    first, last = _extract_user_blocks(lines)
    submitted, info = [], {}
    tools = make_task_agent_tools(
        submitted=submitted,
        valid_lines=[first, last],
        resume_line=1,
        total_lines=len(lines),
        all_lines=lines,
        user_msg="",
    )
    stop_at_last_boundary(tools, path, info)
    tool = next(t for t in tools if t.name == "submit_atom")

    def submit(line, intent, score):
        fc = FunctionCall(
            function=tool,
            arguments=dict(start_line=line, intent=intent, summary=intent, ux_score=score),
        )
        fc.execute()
        return fc.result

    assert submit(first, "Create database table", 7).startswith("ok:")
    assert not tool.stop_after_tool_call and not info
    assert submit(last, "Find oldest row", 11).startswith("error:")
    assert not tool.stop_after_tool_call and not info
    assert submit(last, "Find oldest row", 8).startswith("ok:")
    assert tool.stop_after_tool_call and info["split_last_line"] == last
    assert [a["start_line"] for a in submitted] == [first, last]


def test_online_evolution(tmp_path, monkeypatch):
    pytest.importorskip("xskill")
    monkeypatch.setenv(siliconflow.key_name("XSkill"), "stub")
    run = subprocess.run

    def local(cmd, **kwargs):
        assert cmd[2] == "agentmemorybench.memories.xskill.learn"
        assert kwargs["timeout"] == 1800
        assert kwargs["env"]["XSKILL_MODEL"] == MEMORY.get("model", "test-agent")
        assert kwargs["env"][siliconflow.key_name("XSkill")] == "stub"
        if cmd[-1] == "traj_000000":
            kwargs["env"]["AMB_TEST_REPEAT"] = "1"
        # Running a test file directly puts tests/ first. A shared editable
        # install may point to a different checkout than this worktree.
        script = Path(__file__).resolve()
        kwargs["env"]["PYTHONPATH"] = str(script.parents[1])
        return run([sys.executable, str(script), *cmd[3:]], **kwargs)

    monkeypatch.setattr(subprocess, "run", local)
    ctx = SimpleNamespace(
        run=tmp_path, completed=[], slots=BoundedSemaphore(1), plan={"model": "test-agent"}
    )
    raw = Path(__file__).parent / "fixtures/xskill_sql.jsonl"
    with closing(XSkill(ctx)) as bank:
        usage = MemoryUsage()
        bank.update(
            MemoryEvent(
                0,
                "locomo",
                "session",
                [dict(role="user", content="Find the earliest titles in SQL.")],
            ),
            usage=usage,
        )
        assert not list(bank.skills_dir.iterdir()) and usage.llm_calls > 0
        log = next(bank.store.glob("traj_000000.*.calls.jsonl"))
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        split = [r for r in calls if r["stage"] == "split"]
        assert len(split) == 1 and split[0]["tools"] == ["submit_atom"]
        receipt = json.loads((bank.store / "traj_000000.update.json").read_text())
        assert receipt["split_last_line"] > 0
        assert receipt["max_context"] == MEMORY.get("max_context", 32768)
        assert calls[1]["stage"] == "cluster" and calls[1]["call"] == 1
        assert "Find earliest titles" not in log.read_text()
    ctx.completed = [{}]
    with closing(XSkill(ctx)) as bank:
        first = bank.update(
            MemoryEvent(1, "dbbench-std", "execution", [], 1, native_log=raw), usage=MemoryUsage()
        )
        assert first["skills_published"] == 1
        assert "VIOLET-73" not in (bank.store / "traj_000001.md").read_text(encoding="utf8")
        assert first["split_calls"] == 24 and first["split_forced_finals"] == 0
        assert first["cluster_missing_skill_reads"] == 1
        assert first["skill_available_targets"] == first["skill_invocations"] == 0
        skill = bank.skills_dir / "sql-extrema" / "SKILL.md"
        assert "traj_000001" in skill.read_text()
        assert not (skill.parent / ".git").exists()
    with closing(XSkill(ctx)) as bank:
        # A committed XSkill snapshot may be one event ahead of the runner.
        assert not list(bank.skills_dir.iterdir())
        with monkeypatch.context() as patch:
            patch.setattr(bank, "_learn", lambda name: pytest.fail("unexpected replay"))
            restored = bank.update(
                MemoryEvent(1, "dbbench-std", "execution", [], 1, native_log=raw),
                usage=MemoryUsage(),
            )
            assert restored == first
        assert "traj_000001" in (bank.skills_dir / "sql-extrema" / "SKILL.md").read_text()
    ctx.completed.append({})
    with closing(XSkill(ctx)) as bank:
        usage = MemoryUsage()
        with monkeypatch.context() as patch:
            patch.setattr(
                bank, "_learn", lambda name: {"account_error": "XSkill: invalid key", "tokens": []}
            )
            with pytest.raises(siliconflow.AccountPaused):
                bank.update(MemoryEvent(2, "locomo", "qa", [], 0, native_log=raw), usage=usage)
            assert "traj_000001" in (bank.skills_dir / "sql-extrema" / "SKILL.md").read_text()
            assert not (bank.store / "traj_000002.update.json").exists()
        final = bank.update(MemoryEvent(2, "locomo", "qa", [], 0, native_log=raw), usage=usage)
        assert final["skill_available_targets"] == final["skill_invoked_targets"] == 1
        assert final["skill_loaded_targets"] == final["skill_loads"] == 1
        assert "VIOLET-73" in (bank.store / "traj_000002.md").read_text(encoding="utf8")
        for phase in ("split", "cluster", "edit"):
            assert final[f"{phase}_elapsed_s"] > 0
            assert final[f"{phase}_tokens"] == 13 * final[f"{phase}_calls"]
        assert sum(final[f"{p}_calls"] for p in ("split", "cluster", "edit")) == usage.llm_calls
        assert usage.actual_writes == 1 and usage.llm_input_tokens == usage.llm_calls * 10
        assert "traj_000002" in (bank.skills_dir / "sql-extrema" / "SKILL.md").read_text()
        audit = json.loads((bank.store / "traj_000002.update.json").read_text())
        assert audit["loaded"] == ["sql-extrema"] and audit["atoms"][0]["reported"] == []
        assert set(audit["stages"]) == {"split", "cluster", "edit"}
        assert audit["stages"].count("edit") >= 22
        assert ctx.slots.acquire(False)


if __name__ == "__main__":
    scripted_worker()


@pytest.mark.parametrize("prior", [0, 5, 6])
def test_edit_recovery(tmp_path, monkeypatch, prior):
    from zipfile import ZipFile
    from agentmemorybench.memories.xskill.memory import exhausted_reads

    monkeypatch.setenv(siliconflow.key_name("XSkill"), "stub")
    raw = (Path(__file__).parent / "fixtures/xskill_sql.jsonl").read_text(encoding="utf8")
    raw += "\n" + "\n".join(
        line.replace("tool_0", "tool_2") for line in raw.splitlines() if "tool_0" in line
    )
    path = tmp_path / "raw.jsonl"
    path.write_text(raw, encoding="utf8")
    store = tmp_path / "xskill"
    store.mkdir()
    with ZipFile(store / "slot-1.zip", "w") as z:
        z.writestr("completed", "1")
        z.writestr("main.json", '["sql-extrema"]')
        z.writestr("skills/sql-extrema/SKILL.md", "existing")
    name = "traj_000001"

    def log(i, tool="read_traj"):
        (store / f"{name}.{i}.calls.jsonl").write_text(
            json.dumps(dict(stage="edit", tools=[tool], requested=64, limit=64, final=True))
        )

    for i in range(prior):
        log(i)
    ctx = SimpleNamespace(run=tmp_path, slots=None, completed=[None], plan=dict(model="test-agent"))
    event = MemoryEvent(1, "locomo", "qa", [], 0, native_log=path)
    usage = MemoryUsage()
    seen = []
    with closing(XSkill(ctx)) as bank:

        def learn(name):
            body = (bank.root / "trajectories" / (name + ".md")).read_text(encoding="utf8")
            seen.append(body.count("VIOLET-73"))
            if prior == 5 and len(seen) == 1:
                log(5)
                return dict(
                    error="RuntimeError: Skill edit did not commit: sql-extrema", tokens=[[10, 3]]
                )
            info = dict(tokens=[[11, 2]], published=[], metrics={})
            (bank.root / "result.json").write_text(json.dumps(info))
            return info

        monkeypatch.setattr(bank, "_learn", learn)
        metrics = bank.update(event, usage=usage)
        assert seen == {0: [2], 5: [2, 1], 6: [1]}[prior]
        assert usage.llm_calls == len(seen)
        assert metrics == bank.update(event, usage=MemoryUsage())
        assert path.read_text(encoding="utf8") == raw
        if prior:
            assert metrics["xskill_collapsed_skill_bodies"] == 1
            assert metrics["xskill_recovery_tokens"] == 13
            log(5, "write_file")
            assert not exhausted_reads(store, name)
        else:
            assert not metrics
