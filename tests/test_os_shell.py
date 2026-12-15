"""Exercise the patched worker method with Linux Bash and actual PTY chunks."""

import asyncio
import os
from types import SimpleNamespace

import pytest

from scripts.fix_os_shell import patch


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
