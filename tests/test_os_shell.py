"""Exercise the patched worker method with Linux Bash and actual PTY chunks."""

import asyncio
import os
from types import SimpleNamespace

import pytest

from scripts.fix_os_shell import original_order, patch, patch_login, pin_config, wait_for_worker


def test_pin_legacy_order_after_docker_recreate(tmp_path):
    import yaml

    names = "Q09 N225 Q47 N11 Q49 Q49 Q19 N4 Q30 Q30 Q30 Q30 Q30 Q30 N37 N41 N41 N41 N41".split()
    reference = tmp_path / "os-order.txt"
    reference.write_text(" ".join(names))
    rows = [
        [f"/app/data/os_interaction/data/4/{name}.json", i]
        for name in reversed(list(dict.fromkeys(names)))
        for i in range(names.count(name))
    ]
    current = [["/app/data/os_interaction/data/1/a.json", i] for i in range(18)] + rows
    current += [["/app/data/os_interaction/data/7/b.json", i] for i in range(107)]
    order = original_order(current, reference)
    assert order[25] == ["/app/data/os_interaction/data/4/N4.json", 0]
    assert sorted(order) == sorted(current)
    groups = [
        dict(problem_file=f"data/os_interaction/data/{d}/*.json", script_dir=str(d))
        for d in (1, 4, 7)
    ]
    raw = yaml.safe_dump({"os-std": {"parameters": {"data_config": {"files": groups}}}})
    specs = yaml.safe_load(pin_config(raw, order))["os-std"]["parameters"]["data_config"]["files"]
    assert ["/app/" + item["problem_file"] for item in specs] == [
        path for path, i in order if i == 0
    ]
    assert all(item["script_dir"] == "4" for item in specs[1:-1])
    reference.write_text(" ".join(names[:-1]))
    with pytest.raises(ValueError, match="row counts"):
        original_order(current, reference)


def test_login_start_uses_a_separate_persistent_shell():
    from unittest.mock import AsyncMock

    original = """class OSInteraction:
    async def start(self, container, config):
        if config.start:
            if True:
                start = await container.execute(config.start[1])
                return start.exit_code
"""
    scope = {}
    exec(patch_login(original), scope)
    worker = scope["OSInteraction"]()
    container = SimpleNamespace(
        container_id="test",
        execute_independent=AsyncMock(return_value=(0, b"", b"")),
        controller=SimpleNamespace(create_shell=AsyncMock()),
        execute=AsyncMock(return_value=SimpleNamespace(exit_code=0)),
    )
    config = SimpleNamespace(start=("bash", "prepare && su - jack"))
    assert asyncio.run(worker.start(container, config)) is None
    container.execute_independent.assert_awaited_once_with(("bash", "prepare"))
    container.controller.create_shell.assert_awaited_once_with("test", shell="su - jack")
    container.execute.assert_not_called()
    config.start = ("bash", "var=3.14")
    assert asyncio.run(worker.start(container, config)) == 0
    container.execute.assert_awaited_once_with("var=3.14")


def test_wait_for_new_worker_heartbeat(monkeypatch):
    from unittest.mock import Mock

    address = "http://172.18.0.6:5021/api"
    monkeypatch.setattr(
        "scripts.fix_os_shell.subprocess.check_output", lambda *a, **kw: "172.18.0.6\n"
    )
    probe = Mock()
    monkeypatch.setattr("scripts.fix_os_shell.subprocess.run", probe)
    monkeypatch.setattr("scripts.fix_os_shell.time.sleep", lambda _: None)
    controller = Mock()
    controller.list_workers.side_effect = [
        {"os-std": {"workers": {"1": dict(address=url, status="ALIVE", last_visit=stamp)}}}
        for url, stamp in [
            (address, "old"),
            (address, "old"),
            ("http://172.18.0.7:5021/api", "other"),
            (address, "fresh"),
        ]
    ]
    wait_for_worker(controller)
    assert probe.call_args.args[0][-1] == address + "/get_sessions"
    assert controller.list_workers.call_count == 4


def test_shell_patch():
    old = """import asyncio
class Worker:
    async def create_shell(self):
        stream = None
        # consume first prompt
        pass

    async def execute_shell(self):
        ignored_first_line = False

    async def get_env_variables(self):
        pass
"""
    new = patch(old)
    assert "self._run_shell_command(stream, ':')" in new
    assert "ignored_first_line" not in new
    compile(new, "docker.py", "exec")


@pytest.mark.skipif(os.name != "posix", reason="Linux PTY integration test")
@pytest.mark.parametrize("stdin_eof", [False, True])
def test_persistent_bash(stdin_eof):
    import inspect
    import pty
    from scripts.fix_os_shell import Shell, patch_stdin

    if stdin_eof:
        scope = {"asyncio": asyncio}
        exec(patch_stdin(inspect.getsource(Shell)), scope)
        Shell = scope["Shell"]

    pid, fd = pty.fork()
    if not pid:
        os.execve(
            "/bin/bash", ["bash", "--norc", "-i"], {"PATH": "/usr/bin:/bin", "PS1": "root@demo:/# "}
        )

    class Stream:
        async def write_in(self, data):
            os.write(fd, data)

        async def read_out(self):
            import select

            assert select.select([fd], [], [], 3)[0], "no shell response"
            return SimpleNamespace(data=os.read(fd, 13))

    worker = Shell()
    worker._shells = {"test": Stream()}

    def run(script):
        return asyncio.run(worker.execute_shell("test", script)).replace(b"\r\n", b"\n").decode()

    try:
        assert run("echo test") == "test\n"
        assert run("# first\ncd /tmp\nx='你好'\nprintf 'one\\n'\necho two") == "one\ntwo\n"
        assert run('echo "$PWD $x"') == "/tmp 你好\n"
        assert run("printf 'root@demo:/# '; printf stderr >&2") == "root@demo:/# stderr"
        assert run("false") == ""
        if stdin_eof:
            assert run("if read -t 2 reply; then echo input; else echo $?; fi") == "1\n"
            assert run("printf 'pipe\\n' | cat; cat <<'END'\ndoc\nEND") == "pipe\ndoc\n"
            assert run('echo "$PWD $x"') == "/tmp 你好\n"
        assert run("echo final") == "final\n"
    finally:
        os.close(fd)
        os.waitpid(pid, 0)
