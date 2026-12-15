"""Exercise the patched worker method with Linux Bash and actual PTY chunks."""

import asyncio
import os
from types import SimpleNamespace

import pytest

from scripts.fix_os_shell import patch, wait_for_worker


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
def test_persistent_bash():
    import pty
    from scripts.fix_os_shell import Shell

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
        assert run("echo final") == "final\n"
    finally:
        os.close(fd)
        os.waitpid(pid, 0)
