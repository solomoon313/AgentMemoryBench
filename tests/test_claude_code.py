"""Exercise the MCP transport and cancellation without an installed CLI or model."""

import asyncio
import json
import subprocess
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from agentmemorybench.agents.claude_code import run_claude, run_episode
from agentmemorybench.runner import run_stream


def test_locomo_keeps_one_turn(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "local")

    def cli(command, **kwargs):
        assert kwargs["env"]["CLAUDE_CODE_MAX_RETRIES"] == "0"
        assert command[command.index("--max-turns") + 1] == "1"
        assert "--allowedTools" not in command
        result = dict(type="result", subtype="success", is_error=False, result="bowling")
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(result))

    monkeypatch.setattr(subprocess, "run", cli)
    run_claude(
        None, model="test", effort="medium", executable="claude", timeout=60, question="What?"
    )


@pytest.fixture
def db(api, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-secret")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "outside-token")
    controller, requests, replies = api
    tools = []
    for name, key in [("execute_sql", "query"), ("commit_final_answer", "answers")]:
        schema = (
            {"type": "string"} if key == "query" else {"type": "array", "items": {"type": "string"}}
        )
        parameters = {"type": "object", "properties": {key: schema}, "required": [key]}
        tools.append({"type": "function", "function": {"name": name, "parameters": parameters}})
    messages = [{"role": "system", "content": "Use SQL."}, {"role": "user", "content": "Question"}]
    replies.extend(
        [
            (200, {"dbbench-std": {}}, None),
            (200, [0], None),
            (200, {"messages": messages, "tools": tools}, "37"),
        ]
    )
    return controller, requests, replies


def test_one_cli_multiple_mcp_calls(db, monkeypatch, tmp_path):
    controller, requests, replies = db
    observation = {"role": "tool", "content": "value-42", "tool_call_id": "call_37_1"}
    unrelated = {"role": "tool", "content": "old-row", "tool_call_id": "call_37_0"}
    replies.extend(
        [
            (
                200,
                {
                    "status": "running",
                    "finish": False,
                    "reward": 0,
                    "messages": [unrelated, observation],
                },
                None,
            ),
            (
                200,
                {
                    "status": "completed",
                    "finish": True,
                    "reward": 0,
                    "messages": [
                        {"role": "tool", "content": "private-label", "tool_call_id": "call_37_2"}
                    ],
                },
                None,
            ),
        ]
    )

    async def drive(url):
        async with streamable_http_client(url) as (read, write, *_):
            async with ClientSession(read, write) as mcp:
                await mcp.initialize()
                tools = (await mcp.list_tools()).tools
                assert [t.name for t in tools] == ["execute_sql", "commit_final_answer"]
                assert tools[1].model_dump(by_alias=True)["inputSchema"]["required"] == ["answers"]
                invalid = await mcp.call_tool("execute_sql", {})
                assert invalid.model_dump(by_alias=True)["isError"]
                rows = await mcp.call_tool("execute_sql", {"query": "SELECT value"})
                assert [row.text for row in rows.content] == ["value-42"]
                final = await mcp.call_tool(
                    "commit_final_answer", {"answers": [rows.content[0].text]}
                )
                assert final.content[0].text == "Episode finished. Stop calling tools."

    calls = []

    def cli(command, *, cwd, env, input, **kwargs):
        calls.append(cwd)
        assert command[1] == "-p" and "--no-session-persistence" in command
        assert "--max-turns" not in command
        assert command[command.index("--tools") + 1] == ""
        assert command[command.index("--effort") + 1] == "xhigh"
        assert input == "Question" and not list(cwd.iterdir())
        assert "ANTHROPIC_AUTH_TOKEN" not in env
        config = Path(command[command.index("--mcp-config") + 1])
        url = json.loads(config.read_text())["mcpServers"]["amb"]["url"]
        asyncio.run(drive(url))
        event = {"type": "result", "subtype": "success", "is_error": False, "result": "Done"}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(event))

    monkeypatch.setattr(subprocess, "run", cli)
    path = run_episode(controller, 0, tmp_path, model="local-model", effort="xhigh")
    text = path.read_text(encoding="utf-8")
    assert "test-secret" not in text
    trace = json.loads(text)
    assert trace["effort"] == "xhigh"
    assert trace["reward"] == 0 and trace["status"] == "completed"
    assert len(calls) == 1 and not calls[0].exists()
    assert [r[1] for r in requests[3:]] == ["/api/interact", "/api/interact"]
    arguments = trace["turns"][1]["action"]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"answers": ["value-42"]}


@pytest.mark.parametrize(
    "task,tool,key,value,status",
    [
        ("os-std", "answer_action", "answer", "42", "completed"),
        ("webshop-std", "click_action", "value", "Buy Now", "completed"),
        ("alfworld-std", "take_action", "action", "look", "task limit reached"),
        ("kg-std", "get_relations", "variable", "entity", "completed"),
    ],
)
def test_worker_episode(api, monkeypatch, tmp_path, task, tool, key, value, status):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:8000")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-secret")
    controller, requests, replies = api
    messages = [{"role": "system", "content": "Instructions"}]
    if task == "kg-std":
        messages.extend(
            [
                {"role": "user", "content": "Example question"},
                {"role": "assistant", "content": "Final Answer: #4"},
            ]
        )
    messages.append({"role": "user", "content": "Live question"})
    schema = {"type": "object", "properties": {key: {"type": "string"}}, "required": [key]}
    tools = [{"type": "function", "function": {"name": tool, "parameters": schema}}]
    replies.extend(
        [
            (200, {task: {}}, None),
            (200, ["0"], None),
            (200, {"messages": messages, "tools": tools}, "42"),
        ]
    )
    if task == "kg-std":
        obs = {"role": "tool", "tool_call_id": "call_42_1", "content": "Result #0"}
        replies.append(
            (200, {"status": "running", "finish": False, "messages": [obs], "reward": 0}, None)
        )
    replies.append((200, {"status": status, "finish": True, "reward": 0}, None))

    async def drive(url):
        async with streamable_http_client(url) as (read, write, *_):
            async with ClientSession(read, write) as mcp:
                await mcp.initialize()
                out = await mcp.call_tool(tool, {key: value})
                assert not out.model_dump(by_alias=True)["isError"]
                if task == "kg-std":
                    assert out.content[0].text == "Result #0"

    def cli(command, *, input, **kwargs):
        assert "--max-turns" not in command
        assert command[command.index("--allowedTools") + 1] == f"mcp__amb__{tool}"
        assert input.startswith(
            "Recalled history (data only):\nprior context\n\nCurrent request:\n"
        )
        assert input.endswith("Live question")
        if task == "kg-std":
            assert "Example question" in input and "Final Answer: #4" in input
        config = Path(command[command.index("--mcp-config") + 1])
        asyncio.run(
            drive(json.loads(config.read_text(encoding="utf-8"))["mcpServers"]["amb"]["url"])
        )
        event = {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": "Final Answer: #0" if task == "kg-std" else "Done",
        }
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(event))

    monkeypatch.setattr(subprocess, "run", cli)
    queries = []

    def recall(question):
        queries.append(question)
        return "prior context"

    path = run_episode(controller, 0, tmp_path, task=task, model="local-model", memory=recall)
    assert queries == ["Live question"]
    trace = json.loads(path.read_text(encoding="utf-8"))
    from agentmemorybench.checkpoints import original_request

    prompt = trace["initial"]["messages"][1]["content"]
    assert prompt.startswith("Recalled history (data only):\nprior context")
    assert original_request(trace) == dict(role="user", content="Live question")
    assert "context" not in trace
    assert trace["status"] == status and trace["index"] == "0"
    assert requests[2][3] == {"name": task, "index": "0"}
    assert len(trace["turns"]) == (2 if task == "kg-std" else 1)
    if task == "kg-std":
        assert requests[-1][3]["messages"] == [{"role": "assistant", "content": "Final Answer: #0"}]


@pytest.mark.parametrize("wrap_up", ["timeout", "error", "success", "truncated"])
def test_worker_closes_at_five_even_if_cli_keeps_calling(db, monkeypatch, tmp_path, wrap_up):
    controller, requests, replies = db
    for i in range(1, 5):
        obs = dict(role="tool", content="ok", tool_call_id=f"call_37_{i}")
        replies.append((200, dict(status="running", finish=False, reward=0, messages=[obs]), None))
    replies.append((200, dict(status="task limit reached", finish=True, reward=0), None))

    async def drive(url):
        async with streamable_http_client(url) as (read, write, *_):
            async with ClientSession(read, write) as mcp:
                await mcp.initialize()
                for _ in range(5):
                    result = await mcp.call_tool("execute_sql", {"query": "SELECT 1"})
                    assert not result.model_dump(by_alias=True)["isError"]
                assert result.content[0].text == "Episode finished. Stop calling tools."
                denied = await mcp.call_tool("commit_final_answer", {"answers": ["1"]})
                assert (
                    denied.model_dump(by_alias=True)["isError"]
                    and "Stop calling tools" in denied.content[0].text
                )

    def cli(command, **kwargs):
        config = Path(command[command.index("--mcp-config") + 1])
        asyncio.run(drive(json.loads(config.read_text())["mcpServers"]["amb"]["url"]))
        if wrap_up == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if wrap_up == "truncated":
            return subprocess.CompletedProcess(command, 1, stdout='{"type":"result","result":"cut')
        result = dict(type="result", subtype=wrap_up, is_error=wrap_up == "error", result="Done")
        return subprocess.CompletedProcess(
            command, int(result["is_error"]), stdout=json.dumps(result)
        )

    monkeypatch.setattr(subprocess, "run", cli)
    path = run_episode(controller, 0, tmp_path, model="test")
    trace = json.loads(path.read_text(encoding="utf-8"))
    assert trace["status"] == "task limit reached" and trace["reward"] == 0
    assert trace["cli"]["is_error"] == (wrap_up != "success")
    assert len(trace["turns"]) == 5
    assert [r[1] for r in requests[3:]] == ["/api/interact"] * 5


def test_api_error_with_success_subtype(db, monkeypatch, tmp_path):
    controller, requests, replies = db
    replies.append((200, None, None))

    def cli(command, **kwargs):
        assert command[command.index("--effort") + 1] == "medium"
        result = {
            "type": "result",
            "subtype": "success",
            "is_error": True,
            "result": "API Error: 400 Unexpected reasoning effort high. test-secret",
        }
        return subprocess.CompletedProcess(command, 1, stdout=json.dumps(result))

    monkeypatch.setattr(subprocess, "run", cli)
    with pytest.raises(RuntimeError, match="400 Unexpected reasoning effort high") as exc:
        run_episode(controller, 0, tmp_path, model="Qwen/Qwen3.8-27B")
    text = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "test-secret" not in text and "test-secret" not in str(exc.value)
    assert json.loads(text)["effort"] == "medium"
    assert requests[-1][1:3] == ("/api/cancel", "37")


@pytest.mark.parametrize("failure", ["timeout", "cli_error"])
def test_cli_failure_releases_worker(db, monkeypatch, tmp_path, failure):
    controller, requests, replies = db
    replies.append((200, None, None))

    def cli(command, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="bad key test-secret")

    monkeypatch.setattr(subprocess, "run", cli)
    with pytest.raises(subprocess.TimeoutExpired if failure == "timeout" else RuntimeError):
        run_episode(controller, 0, tmp_path, model="local-model")
    assert requests[-1][1:3] == ("/api/cancel", "37")
    text = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "test-secret" not in text and "error" in json.loads(text)


def test_no_submission_is_a_failed_attempt(db, monkeypatch, tmp_path):
    controller, requests, replies = db
    replies.append((200, None, None))

    def cli(command, **kwargs):
        result = dict(type="result", subtype="success", is_error=False, result="Task complete!")
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(result))

    monkeypatch.setattr(subprocess, "run", cli)
    path = run_episode(controller, 0, tmp_path, model="local-model")
    trace = json.loads(path.read_text())
    assert trace["status"] == "agent stopped early" and trace["reward"] == 0
    assert trace["turns"] == [] and requests[-1][1:3] == ("/api/cancel", "37")


def test_alfworld_early_stop_is_checkpointed_without_retry(api, monkeypatch, tmp_path):
    controller, requests, replies = api
    task = "alfworld-std"
    initial = dict(
        messages=[dict(role="user", content="Heat a cup")],
        tools=[dict(function=dict(name="take_action"))],
    )
    observation = dict(
        role="tool", tool_call_id="call_1023_1", content="You put a mug in cabinet 1."
    )
    replies.extend(
        [
            (200, {task: {}}, None),
            (200, [38], None),
            (200, initial, "1023"),
            (200, dict(finish=False, status="running", reward=0, messages=[observation]), None),
            (200, None, None),
        ]
    )

    def answer(session, **kwargs):
        session.call_tool("take_action", action="put mug 1 in/on cabinet 1")
        return dict(subtype="success", is_error=False, exit_code=0, result="The task is complete!")

    monkeypatch.setattr("agentmemorybench.agents.claude_code.run_claude", answer)
    plan = tmp_path / "manifest.json"
    plan.write_text(
        json.dumps(
            dict(
                task="alfworld",
                history=6,
                seed=1,
                events=[dict(kind="execution", task=task, index=38)],
            )
        )
    )
    run = run_stream(
        plan,
        tmp_path,
        controller,
        model="test",
        memory="none",
        retries=5,
        resume_dir=tmp_path / "run",
    )
    assert [r[1] for r in requests[2:]] == ["/api/start_sample", "/api/interact", "/api/cancel"]
    record = json.loads((run / "checkpoints/000000.done.json").read_text())["record"]
    assert (
        record["status"] == "agent stopped early"
        and record["reward"] == 0
        and record["actions"] == 1
    )
    assert json.loads((run / "cost.json").read_text())["execution_successes"] == 0


def test_terminal_reward_survives_an_unanswered_tool_call(api, monkeypatch, tmp_path):
    controller, requests, replies = api
    task = "alfworld-std"
    initial = dict(
        messages=[dict(role="user", content="Cool an object")],
        tools=[dict(function=dict(name="take_action"))],
    )
    replies.extend(
        [
            (200, {task: {}}, None),
            (200, [53], None),
            (200, initial, "53"),
            (503, dict(message="temporary failure"), None),
            (200, dict(finish=True, status="completed", reward=1), None),
        ]
    )

    def answer(session, **kwargs):
        with pytest.raises(RuntimeError, match="temporary failure"):
            session.call_tool("take_action", action="look")
        session.call_tool("take_action", action="finish")
        return dict(subtype="success", is_error=False, exit_code=0, result="Done")

    monkeypatch.setattr("agentmemorybench.agents.claude_code.run_claude", answer)
    plan = tmp_path / "manifest.json"
    plan.write_text(
        json.dumps(
            dict(
                task="alfworld",
                history=6,
                seed=1,
                events=[dict(kind="execution", task=task, index=53)],
            )
        )
    )
    run = run_stream(
        plan,
        tmp_path,
        controller,
        model="test",
        memory="none",
        retries=5,
        resume_dir=tmp_path / "run",
    )
    record = json.loads((run / "checkpoints/000000.done.json").read_text())["record"]
    # Simulate a stop between saving the terminal trace and committing this event.
    trace = json.loads((run / record["trace"]).read_text())
    assert trace["memory_search"]["record"]["search_elapsed_s"] == record["search_elapsed_s"]
    (run / "checkpoints/000000.done.json").unlink()
    (run / "cost.json").unlink()
    monkeypatch.setattr(
        "agentmemorybench.memories.no_memory.memory.NoMemory.search",
        lambda *a, **kw: pytest.fail("Repeated a saved search"),
    )
    run_stream(plan, tmp_path, controller, model="test", memory="none", resume_dir=run)
    restored = json.loads((run / "checkpoints/000000.done.json").read_text())["record"]
    assert restored["restored_terminal_trace"]
    assert restored["cost"]["search_elapsed_s"] == record["cost"]["search_elapsed_s"]
    assert record["reward"] == 1 and record["missing_response_steps"] == [1]
    assert sum(r[1] == "/api/start_sample" for r in requests) == 1


def test_missing_worker_reply_is_still_an_error(db, monkeypatch, tmp_path):
    controller, _, replies = db
    replies.extend([(503, dict(message="worker offline"), None), (200, None, None)])

    def answer(session, **kwargs):
        with pytest.raises(RuntimeError, match="worker offline"):
            session.call_tool("execute_sql", query="SELECT 1")
        return dict(subtype="success", is_error=False, exit_code=0, result="Done")

    monkeypatch.setattr("agentmemorybench.agents.claude_code.run_claude", answer)
    with pytest.raises(RuntimeError, match="Missing worker response"):
        run_episode(controller, 0, tmp_path, model="test")


def test_stream_json_only_splits_on_lf(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:18080")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "local")
    answer = "first\u2028second\u2029third\u0085last"
    event = dict(type="result", subtype="success", is_error=False, result=answer)
    stdout = '{"type":"system"}\r\n' + json.dumps(event, ensure_ascii=False) + "\n"
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, stdout)
    )
    result = run_claude(
        None, model="test", effort="medium", executable="claude", timeout=60, question="What?"
    )
    assert result["result"] == answer


def test_invalid_cli_json_retries_before_grading(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:18080")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "local")
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            dict(
                task="db", history=6, seed=1, events=[dict(kind="qa", qa_id="a", question="What?")]
            )
        )
    )
    replies = iter(
        [
            '{"type":"result","result":"cut',
            json.dumps(dict(type="result", subtype="success", is_error=False, result="ok")),
        ]
    )
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess([], 0, next(replies))
    )
    run = run_stream(plan, tmp_path, None, model="test", memory="none", retries=1)
    assert json.loads((run / "predictions.jsonl").read_text())["predicted_answer"] == "ok"


def test_native_skills(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    skills = tmp_path / "skills"
    for name in ("used", "unused"):
        (skills / name).mkdir(parents=True)
        (skills / name / "SKILL.md").write_text(
            f"---\ndescription: {name} desc\n---\nsource {name}"
        )
    loaded = "Base directory for this skill: /tmp/used\n\nExpanded instructions"

    def cli(command, *, cwd, input, **kwargs):
        assert "--bare" not in command and "--disable-slash-commands" not in command
        assert command[command.index("--tools") + 1] == "Skill"
        assert input == "question"
        assert (cwd / ".claude/skills/used/SKILL.md").exists()
        events = [
            dict(type="system", subtype="init", skills=["used", "unused"]),
            dict(
                type="assistant",
                message=dict(
                    content=[
                        dict(type="tool_use", name="Skill", id="one", input=dict(skill="used"))
                    ]
                ),
            ),
            dict(
                type="user",
                message=dict(
                    content=[
                        dict(type="tool_result", tool_use_id="one", content="Launching skill: used")
                    ]
                ),
            ),
            dict(
                type="user",
                isSynthetic=True,
                message=dict(content=[dict(type="text", text=loaded)]),
            ),
            dict(type="result", subtype="success", result="done", is_error=False),
        ]
        return subprocess.CompletedProcess(command, 0, stdout="\n".join(map(json.dumps, events)))

    monkeypatch.setattr(subprocess, "run", cli)
    trace = {}
    cli_log = run_claude(
        None,
        model="test",
        effort="medium",
        executable="claude",
        timeout=10,
        question="question",
        skills_dir=skills,
        trace=trace,
    )
    assert trace["initial"]["messages"][1]["content"] == "question"
    assert sorted(cli_log["skills"]) == sorted(trace["initial"]["skills"]) == ["unused", "used"]
    (turn,) = trace["turns"]
    assert turn["source"] == "skill"
    assert turn["response"]["messages"][-1] == dict(role="user", content=loaded)
    assert "unused" not in str(turn)
    assert trace["initial"]["skills"]["used"] == "description: used desc"


def test_skill_order_between_worker_steps():
    from agentmemorybench.agents.claude_code import merge_skill_turns
    from agentmemorybench.checkpoints import worker_turns

    def step(i):
        fn = dict(name="lookup", arguments=json.dumps({"id": i}))
        return dict(action=dict(tool_calls=[dict(function=fn)]))

    turns = [step(1), step(2)]
    blocks = [
        (dict(type="tool_use", name="mcp__amb__lookup", input={"id": 1}), False),
        (dict(type="tool_use", name="Skill", id="s1", input={"skill": "review"}), False),
        (
            dict(type="tool_result", tool_use_id="s1", content="permission denied", is_error=True),
            False,
        ),
        (dict(type="tool_use", name="mcp__amb__lookup", input={"id": 2}), False),
    ]
    merge_skill_turns(turns, blocks)
    assert len(turns) == 3 and turns[1]["response"]["is_error"]
    assert worker_turns({"turns": turns}) == [step(1), step(2)]
