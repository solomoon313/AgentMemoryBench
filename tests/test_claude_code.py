"""Exercise the MCP transport and cancellation without an installed CLI or model."""

import asyncio
import json
import subprocess
from pathlib import Path

import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from agentmemorybench.agents.claude_code import run_db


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
    replies.extend(
        [
            (
                200,
                {"status": "running", "finish": False, "reward": 0, "messages": [observation]},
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
        async with streamable_http_client(url) as (read, write, _):
            async with ClientSession(read, write) as mcp:
                await mcp.initialize()
                tools = (await mcp.list_tools()).tools
                assert [t.name for t in tools] == ["execute_sql", "commit_final_answer"]
                assert tools[1].inputSchema["required"] == ["answers"]
                invalid = await mcp.call_tool("execute_sql", {})
                assert invalid.isError
                rows = await mcp.call_tool("execute_sql", {"query": "SELECT value"})
                assert rows.content[0].text == "value-42"
                final = await mcp.call_tool(
                    "commit_final_answer", {"answers": [rows.content[0].text]}
                )
                assert final.content[0].text == "Episode finished. Stop calling tools."

    calls = []

    def cli(command, *, cwd, env, input, **kwargs):
        calls.append(cwd)
        assert command[1] == "-p" and "--no-session-persistence" in command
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
    path = run_db(controller, 0, tmp_path, model="local-model", effort="xhigh")
    text = path.read_text(encoding="utf-8")
    assert "test-secret" not in text
    trace = json.loads(text)
    assert trace["effort"] == "xhigh"
    assert trace["reward"] == 0 and trace["status"] == "completed"
    assert len(calls) == 1 and not calls[0].exists()
    assert [r[1] for r in requests[3:]] == ["/api/interact", "/api/interact"]
    arguments = trace["turns"][1]["action"]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"answers": ["value-42"]}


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
        run_db(controller, 0, tmp_path, model="Qwen/Qwen3.8-27B")
    text = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "test-secret" not in text and "test-secret" not in str(exc.value)
    assert json.loads(text)["effort"] == "medium"
    assert requests[-1][1:3] == ("/api/cancel", "37")


@pytest.mark.parametrize("failure", ["timeout", "no_submission", "cli_error"])
def test_cli_failure_releases_worker(db, monkeypatch, tmp_path, failure):
    controller, requests, replies = db
    replies.append((200, None, None))

    def cli(command, **kwargs):
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if failure == "cli_error":
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="bad key test-secret")
        result = {"type": "result", "subtype": "success", "is_error": False, "result": "just prose"}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(result))

    monkeypatch.setattr(subprocess, "run", cli)
    with pytest.raises(subprocess.TimeoutExpired if failure == "timeout" else RuntimeError):
        run_db(controller, 0, tmp_path, model="local-model")
    assert requests[-1][1:3] == ("/api/cancel", "37")
    text = next(tmp_path.glob("*.json")).read_text(encoding="utf-8")
    assert "test-secret" not in text and "error" in json.loads(text)
