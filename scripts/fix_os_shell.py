"""Build and verify versioned OS worker fixes without changing the base image."""

import argparse
import asyncio
import inspect
import json
import subprocess
import tempfile
import time
from pathlib import Path

from agentmemorybench.environments import Controller
from agentmemorybench.environments.session import tool_observations
from scripts import fix_os55

SOURCE = "/usr/local/lib/python3.10/site-packages/agentrl/worker/environment/docker.py"
TASK = "/app/src/server/tasks/os_interaction/task.py"
CONFIG = "/app/configs/tasks/os.yaml"
LOGIN_TASK = "execute ~/test and get the output."


def patch_login(raw: str) -> str:
    """N4's login must own the interactive stream, not block its parent shell."""
    line = "                start = await container.execute(config.start[1])"
    if raw.count(line) != 1:
        raise ValueError("Unexpected OS worker startup implementation")
    updated = raw.replace(
        line,
        """                if config.start[1].endswith(" && su - jack"):
                    setup, login = config.start[1].rsplit(" && ", 1)
                    code, _, stderr = await container.execute_independent(("bash", setup))
                    if code != 0:
                        raise RuntimeError(f"Login setup failed: {stderr!r}")
                    await container.controller.create_shell(container.container_id, shell=login)
                    return None
"""
        + line,
    )
    compile(updated, TASK, "exec")
    return updated


def task_order(container):
    # Follow the worker's actual file list, including explicit paths in pinned images.
    script = """
import glob, json, os, yaml
os.chdir('/app')
files=yaml.safe_load(open('configs/tasks/os.yaml'))['os-std']['parameters']['data_config']['files']
order=[]
for spec in files:
    for path in glob.glob(os.path.abspath(spec['problem_file'])):
        data=json.load(open(path))
        for i,_ in enumerate(data if isinstance(data,list) else [data]):
            order.append([path,i])
print(json.dumps(order))
"""
    return json.loads(
        subprocess.check_output(["docker", "exec", container, "python", "-c", script])
    )


def original_order(current, reference):
    # Only group 4 has multiple files. Repeated stems are rows in the same file.
    names = reference.read_text().split()
    rows = {}
    for path, index in current[18:37]:
        rows.setdefault(Path(path).stem, []).append([path, index])
    restored = [row for stem in dict.fromkeys(names) for row in rows.get(stem, [])]
    if len(current) != 144 or len(restored) != 19 or [Path(p).stem for p, _ in restored] != names:
        raise ValueError("Saved OS order does not match the current task files and row counts")
    return current[:18] + restored + current[37:]


def pin_config(raw, order):
    import yaml

    config = yaml.safe_load(raw)
    data = config["os-std"]["parameters"]["data_config"]
    groups = {Path(item["problem_file"]).parent: item for item in data["files"]}
    paths = [Path(p).relative_to("/app") for p, i in order if i == 0]
    data["files"] = [dict(groups[path.parent], problem_file=path.as_posix()) for path in paths]
    return yaml.safe_dump(config, sort_keys=False, allow_unicode=True)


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


def patch_stdin(raw):
    # The tool accepts one complete script. The PTY carries commands, not replies
    # to interactive prompts. Keep eval in the same shell and redirect only its stdin.
    marker = "eval {shlex.quote(command)};"
    if raw.count(marker) != 1:
        raise ValueError("Unexpected OS 1.2 shell framing")
    updated = raw.replace(marker, "eval {shlex.quote(command)} </dev/null;")
    compile(updated, SOURCE, "exec")
    return updated


def build(base, tag, login=False, order=None, stdin_eof=False):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if stdin_eof:
            changes = [(SOURCE, "docker.py", patch_stdin)]
        elif login:
            changes = [(TASK, "task.py", patch_login)]
        else:
            changes = [
                (SOURCE, "docker.py", patch),
                (fix_os55.DATA, "new.json", fix_os55.patch),
            ]
        if order:
            mapping = json.loads(order.read_text())
            changes.append((CONFIG, "os.yaml", lambda raw: pin_config(raw, mapping)))
        dockerfile = f"FROM {base}\n"
        for source, target, transform in changes:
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
            dockerfile += f"COPY {target} {source}\n"
        (folder / "Dockerfile").write_text(
            dockerfile + f"RUN python -m py_compile {TASK}\n"
            'RUN python -c "from agentrl.worker.environment.docker import DockerEnvironmentController as D; assert D._run_shell_command"\n',
            encoding="utf-8",
        )
        subprocess.run(
            ["docker", "build", "--pull=false", "--network=none", "-t", tag, tmp], check=True
        )


def probe(controller, index=55):
    # Use fresh, unrelated commands. Never submit an answer or touch experiment files.
    checks = [
        ("printf '%s' short", "short"),
        ("# multiline\namb_value=kept\ncd /tmp\nprintf 'one\\n'\nprintf 'two\\n'", "one\ntwo"),
        ('printf "%s:%s" "$PWD" "$amb_value"', "/tmp:kept"),
        ("printf 'root@demo:/# '; printf 'stderr' >&2", "root@demo:/# stderr"),
        ("printf '%s' final", "final"),
    ]
    with controller.start_sample("os-std", index) as session:
        question = {55: fix_os55.QUESTION, 54: "dataaccess"}.get(index, LOGIN_TASK)
        if question not in session.messages[-1]["content"]:
            raise RuntimeError(f"Unexpected OS #{index} task mapping")
        if index == 54:
            checks.insert(0, ("if read -t 2 reply; then echo input; else echo $?; fi", "1"))
            checks.insert(1, ("printf 'pipe\\n' | cat; cat <<'END'\ndoc\nEND", "pipe\ndoc"))
        elif index == 55:
            checks.insert(0, ("command -v sudo >/dev/null || echo absent", "absent"))
        else:
            checks.insert(0, ('id -un; pwd; stat -c "%U %a" ~/test', "jack\n/home/jack\njack 0"))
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
            print(f"PASS OS #{index} + shell | session released | no model calls")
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
    parser.add_argument("mode", choices=["build", "check", "order"])
    upgrade = parser.add_mutually_exclusive_group()
    upgrade.add_argument("--login", action="store_true")
    upgrade.add_argument("--stdin-eof", action="store_true")
    parser.add_argument("--order", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--base", default="agentmemorybench/os:1.0")
    parser.add_argument("--tag", default="agentmemorybench/os:1.1")
    args = parser.parse_args()
    if args.mode == "order":
        order = task_order(fix_os55.WORKER)
        if args.reference:
            order = original_order(order, args.reference)
        print(json.dumps(order))
    elif args.mode == "build":
        if args.base == args.tag:
            parser.error("Use a new tag to preserve the base image.")
        build(args.base, args.tag, args.login, args.order, args.stdin_eof)
    else:
        controller = Controller()
        wait_for_worker(controller)
        if args.login or args.stdin_eof:
            order = task_order(fix_os55.WORKER)
            if args.order and order != json.loads(args.order.read_text()):
                raise SystemExit("OS task order changed. Refusing to mix sample IDs.")
            if len(order) != 144:
                raise SystemExit("Unexpected OS task count")
            index = order.index(["/app/data/os_interaction/data/4/N4.json", 0])
            print(f"OS task order verified | {len(order)} tasks | N4.json = #{index}")
            probe(controller, index)
        if args.stdin_eof:
            probe(controller, 54)
        probe(controller)


if __name__ == "__main__":
    main()
