"""Build and verify the OS 1.1 image without changing the base image."""

import argparse
import asyncio
import inspect
import subprocess
import tempfile
import time
from pathlib import Path

from agentmemorybench.environments import Controller
from agentmemorybench.environments.session import tool_observations
from scripts import fix_os55

SOURCE = "/usr/local/lib/python3.10/site-packages/agentrl/worker/environment/docker.py"


class Shell:
    """AgentRL Docker framing tested in d573bb3, kept independent of the worker package."""

    async def execute_shell(self, environment_id: str, command: str, timeout: int = 30) -> bytes:
        if environment_id not in self._shells:
            await self.create_shell(environment_id)
        return await asyncio.wait_for(
            self._run_shell_command(self._shells[environment_id], command), timeout
        )

    @staticmethod
    async def _run_shell_command(stream, command: str) -> bytes:
        import shlex
        import uuid

        # The TTY echoes the printable escapes. Only printf emits the actual delimiters.
        token = uuid.uuid4().hex
        start = f"\x1e{token}S\x1f".encode()
        end = f"\x1e{token}E\x1f".encode()
        # Parse the whole script as one argument and execute it in the current shell.
        line = (
            f"printf '\\036{token}S\\037'; eval {shlex.quote(command)}; "
            f"printf '\\036{token}E\\037'\n"
        )
        await stream.write_in(line.encode())

        data = bytearray()
        while True:
            message = await stream.read_out()
            if message is None:
                raise RuntimeError("Shell closed before command completed")
            # A delimiter may straddle two reads. Avoid rescanning earlier output.
            offset = max(0, len(data) - len(end) + 1)
            data.extend(message.data)
            stop = data.find(end, offset)
            if stop >= 0:
                begin = data.index(start) + len(start)
                return bytes(data[begin:stop])


def patch(raw):
    begin = raw.index("        # consume first prompt", raw.index("    async def create_shell("))
    end = raw.index("    async def get_env_variables(", begin)
    if "ignored_first_line" not in raw[begin:end]:
        raise ValueError("Unexpected AgentRL shell implementation")
    init = "        await asyncio.wait_for(self._run_shell_command(stream, ':'), 5)\n\n"
    methods = (
        inspect.getsource(Shell.execute_shell) + "\n" + inspect.getsource(Shell._run_shell_command)
    )
    updated = raw[:begin] + init + methods + "\n" + raw[end:]
    compile(updated, SOURCE, "exec")
    return updated


def build(base, tag):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for source, target, transform in [
            (SOURCE, "docker.py", patch),
            (fix_os55.DATA, "new.json", fix_os55.patch),
        ]:
            raw = subprocess.check_output(
                [
                    "docker",
                    "run",
                    "--rm",
                    "--pull=never",
                    "--network",
                    "none",
                    "--entrypoint",
                    "cat",
                    base,
                    source,
                ],
                encoding="utf-8",
            )
            (folder / target).write_text(transform(raw), encoding="utf-8")
        (folder / "Dockerfile").write_text(
            f"FROM {base}\nCOPY docker.py {SOURCE}\nCOPY new.json {fix_os55.DATA}\n"
            'RUN python -c "from agentrl.worker.environment.docker import DockerEnvironmentController as D; assert D._run_shell_command"\n',
            encoding="utf-8",
        )
        subprocess.run(
            ["docker", "build", "--pull=false", "--network=none", "-t", tag, tmp], check=True
        )


def probe(controller):
    # Use fresh, unrelated commands. Never submit an answer or touch experiment files.
    checks = [
        ("printf '%s' short", "short"),
        ("# multiline\namb_value=kept\ncd /tmp\nprintf 'one\\n'\nprintf 'two\\n'", "one\ntwo"),
        ('printf "%s:%s" "$PWD" "$amb_value"', "/tmp:kept"),
        ("printf 'root@demo:/# '; printf 'stderr' >&2", "root@demo:/# stderr"),
        ("printf '%s' final", "final"),
    ]
    with controller.start_sample("os-std", 55) as session:
        if fix_os55.QUESTION not in session.messages[-1]["content"]:
            raise RuntimeError("Unexpected OS #55 task mapping")
        checks.insert(0, ("command -v sudo >/dev/null || echo absent", "absent"))
        for script, expected in checks:
            session.call_tool("bash_action", script=script)
            messages = tool_observations(session.turns[-1])
            observed = "".join(m["content"] for m in messages).removeprefix(
                "The output of the OS:\n\n"
            )
            observed = observed.replace("\r\n", "\n").strip()
            print(f"Expected {expected!r}, got {observed!r}")
            if observed != expected:
                raise RuntimeError("OS shell probe failed")
    for _ in range(30):
        if session.session_id not in controller.list_sessions():
            print("PASS OS #55 + shell | session released | no model calls")
            return
        time.sleep(1)
    raise RuntimeError("Probe session still active")


def wait_for_worker(controller, container=fix_os55.WORKER):
    """A recreated worker may inherit an IP still marked ALIVE by the controller."""
    ip = subprocess.check_output(["docker", "exec", container, "hostname", "-i"], text=True).strip()
    address = f"http://{ip}:5021/api"
    print(f"Waiting for {address}/get_sessions and a fresh os-std heartbeat", flush=True)
    # Run inside the new container: its bridge address is not routable from DSW.
    check = """
import sys, time, urllib.request
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for _ in range(60):
    try:
        with client.open(sys.argv[1], timeout=2) as response:
            if response.status == 200:
                break
    except OSError:
        pass
    time.sleep(1)
else:
    sys.exit("OS worker HTTP endpoint did not become ready")
"""
    subprocess.run(
        ["docker", "exec", container, "python", "-c", check, address + "/get_sessions"], check=True
    )
    previous = None
    for _ in range(30):
        workers = controller.list_workers().get("os-std", {}).get("workers", {})
        for worker in workers.values():
            if (
                worker["address"] == address
                and worker["status"] == "ALIVE"
                and not worker.get("stale")
            ):
                if previous is not None and worker["last_visit"] != previous:
                    print(f"OS worker ready at {address} | heartbeat {worker['last_visit']}")
                    return
                previous = worker["last_visit"]
        time.sleep(1)
    raise RuntimeError(f"No fresh os-std heartbeat from {address}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "check"])
    parser.add_argument("--base", default="agentmemorybench/os:1.0")
    parser.add_argument("--tag", default="agentmemorybench/os:1.1")
    args = parser.parse_args()
    if args.mode == "build":
        if args.base == args.tag:
            parser.error("Use a new tag to preserve the base image.")
        build(args.base, args.tag)
    else:
        controller = Controller()
        wait_for_worker(controller)
        probe(controller)


if __name__ == "__main__":
    main()
