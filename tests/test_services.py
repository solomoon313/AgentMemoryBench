"""Exercise the configured subprocess boundary without calling a model."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentmemorybench import services, siliconflow
from scripts import launch


@pytest.mark.parametrize("method", ["none", "mem0", "everos", "awm", "xskill", "ace", "reme"])
def test_launcher_selects_runtime(method, monkeypatch, tmp_path):
    env = os.environ.copy()
    monkeypatch.setattr(launch.os, "environ", env)
    monkeypatch.setattr(launch.os, "execl", lambda *cmd: calls.append(cmd))
    python = Path(launch.METHODS[method].venv) / "bin/python"
    monkeypatch.setattr(Path, "is_file", lambda self: self == python)
    env.update(
        AMB_MEMORY_URL="http://worker:18084/v1",
        AMB_MEMORY_API_KEY="hidden",
        AMB_OUTPUT_ROOT=str(tmp_path),
    )
    calls = []
    monkeypatch.setattr(sys, "argv", ["launch", "smoke", "--memory", method, "--jobs", "3"])
    launch.main()
    (cmd,) = calls
    assert cmd[0] == str(python)
    assert cmd[-2:] == ("--jobs", "3")
    assert cmd[cmd.index("--model") + 1] == "Qwen/Qwen3.8-27B"
    assert cmd[cmd.index("--output") + 1] in env["AMB_RESUME_COMMAND"]
    assert Path(cmd[cmd.index("--output") + 1]).name == (
        "xskill-v12" if method == "xskill" else method
    )
    assert "hidden" not in env["AMB_RESUME_COMMAND"] + env["AMB_SERVICES_JSON"]
    assert json.loads(env["AMB_SERVICES_JSON"])["memory"]["base_url"] == "http://worker:18084/v1"


def test_service_settings_in_fresh_worker():
    config = launch.load_services(Path("configs/services.toml"))
    env = dict(
        os.environ,
        AMB_SERVICES_JSON=json.dumps(config),
        AMB_MEMORY_API_KEY="one",
        AMB_JUDGE_API_KEY="two",
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from pathlib import Path
from agentmemorybench.memories.registry import METHODS, settings_for
from agentmemorybench import siliconflow
from agentmemorybench.evaluation.locomo import MODEL
assert MODEL == 'Qwen/Qwen3-14B'
assert siliconflow.api_key('Judge') == 'two'
for name, spec in METHODS.items():
    if spec.role:
        assert siliconflow.api_key(spec.role) == 'one'
        actual = settings_for(name, Path('README.md'), 16384, 'local')[name]
        assert actual['model'] == 'Qwen/Qwen3.5-9B'
        assert 'model_source' not in actual
        assert 'base_url' not in actual
        assert actual['provider'] == 'vllm'
""",
        ],
        env=env,
        check=True,
    )


def test_configured_credentials_and_thinking(monkeypatch):
    monkeypatch.setitem(services.MEMORY, "provider", "siliconflow")
    monkeypatch.setitem(services.JUDGE, "provider", "vllm")
    monkeypatch.setenv("AMB_MEMORY_API_KEY", "cloud-test")
    monkeypatch.delenv("AMB_JUDGE_API_KEY", raising=False)
    assert siliconflow.api_key("XSkill") == "cloud-test"
    assert siliconflow.api_key("Judge") == "local"
    assert services.thinking_off("siliconflow") == {"enable_thinking": False}
    assert services.thinking_off("vllm") == {"chat_template_kwargs": {"enable_thinking": False}}
    assert siliconflow.redact("cloud-test") == "[redacted]"


@pytest.mark.skipif(
    not Path(".venv/locomo-refined/src/evaluate.py").exists(), reason="Install judge"
)
def test_vllm_judge_request(api, tmp_path, monkeypatch):
    from agentmemorybench.evaluation import locomo

    controller, requests, replies = api
    for name, value in dict(provider="vllm", base_url=controller.base_url, timeout=30).items():
        monkeypatch.setitem(services.JUDGE, name, value)
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps(dict(qa_id="q", question="Which color?", answer=["green"])))
    message = {"role": "assistant", "content": json.dumps({"label": "WRONG"})}
    replies.append((200, {"choices": [{"index": 0, "message": message}]}, None))
    with locomo.online_judge(questions) as grade:
        assert grade(dict(qa_id="q", predicted_answer="blue"), usage={})["llm_score"] == 0
    assert len(requests) == 1
    body = requests[0][3]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "enable_thinking" not in body
