"""Isolated E9 OS worker and verifier. Python 3.11, Docker CLI and a local Linux image."""
import json
import os
from pathlib import Path
import re
import subprocess

LIMIT = 8
IMAGE = os.getenv("E9_OS_IMAGE", "python:3.11-slim")
TOOLS = [
    dict(type="function", function=dict(name=name, description=description, parameters=dict(
        type="object", properties={arg: {"type": "string"}}, required=[arg], additionalProperties=False)))
    for name, arg, description in [
        ("bash_action", "script", "Execute a bash script in /work. Each call starts a fresh shell."),
        ("finish_action", "thought", "Finish a filesystem modification with a short status message."),
        ("answer_action", "answer", "Submit a query answer.")]]
SETUP = """
import json, sys
from pathlib import Path
data = json.load(sys.stdin)
for d in data["directories"]:
    Path(d).mkdir(parents=True, exist_ok=True)
for p, content in data["files"].items():
    Path(p).write_text(content, encoding="ascii")
"""
SNAPSHOT = """
from pathlib import Path
import json
def read():
    files, dirs = {}, []
    size = 0
    for p in Path('.').rglob('*'):
        if p.is_symlink() or len(files) + len(dirs) > 200:
            return None
        if p.is_dir():
            dirs.append(str(p))
        elif p.is_file():
            size += p.stat().st_size
            if size > 65536:
                return None
            files[str(p)] = p.read_bytes().decode('ascii', 'replace')
        else:
            return None
    return dict(files=files, directories=sorted(dirs))
"""
# This script is only sent to disposable verifier episodes.
REPLAY = """
tree = read()
value = solve(INDEX, tree['files'], tree['directories'], OLD)
if isinstance(value, dict):
    for path, content in value.items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(content, encoding='ascii')
elif isinstance(value, list):
    for d in value:
        Path(d).mkdir(parents=True, exist_ok=True)
else:
    print(value)
"""


def docker(*args, data="", check=True):
    result = subprocess.run(["docker", *args], input=data.encode(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=40)
    if check and result.returncode:
        raise RuntimeError(f"Docker {args[0]} failed ({result.returncode}): {result.stderr.decode('utf8', 'replace')[:450]}")
    return result


class Episode:
    def __init__(self, row):
        self.row = row
        self.steps = 0
        self.cid = docker("run", "--pull=never", "--rm", "-d", "--network=none", "--read-only",
                          "--user=65534:65534",
                          "--pids-limit=64", "--cpus=1", "--memory=256m", "--workdir=/work",
                          "--tmpfs=/work:rw,noexec,nosuid,nodev,size=16m,mode=1777",
                          "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
                          "--entrypoint=/usr/bin/setpriv", IMAGE, "--no-new-privs", "/bin/sleep", "3600").stdout.decode().strip()
        try:
            proof = self.python("""
import os
from pathlib import Path
status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
if (os.geteuid(), os.getegid()) != (65534, 65534) or status["NoNewPrivs"].strip() != "1" or any(
    int(status[key], 16) for key in ("CapEff", "CapPrm", "CapInh", "CapAmb")
):
    raise RuntimeError("Unexpected OS worker privileges")
print("OS nonroot, no_new_privs and empty active capability sets verified")
""")
            if not proof.strip():
                raise RuntimeError("OS isolation check returned no evidence")
            self.python(SETUP, json.dumps(row["initial"]))
        except Exception:
            self.close()
            raise
        system = ("You have 8 tool calls including submission. Work only in the isolated /work directory. "
                  "Bash commands start in /work each time. Preserve all input files and directories. "
                  "Leave no extra entries. Paths and matches are case sensitive unless specified otherwise. "
                  "Use answer_action for queries or finish_action after making the requested changes.")
        self.initial = dict(messages=[dict(role="system", content=system), dict(role="user", content=row["prompt"])],
                            tools=TOOLS)

    def python(self, script, data=""):
        return docker("exec", "-i", self.cid, "/usr/bin/setpriv", "--no-new-privs", "python3", "-I", "-B", "-c", script, data=data).stdout

    def snapshot(self):
        return json.loads(self.python(SNAPSHOT + "\nprint(json.dumps(read()))"))

    def interact(self, message):
        call, = message["tool_calls"]
        func = call["function"]
        name, args = func["name"], json.loads(func["arguments"])
        self.steps += 1
        status, reward = "running", 0.
        if name == "bash_action":
            script = args["script"]
            if re.search(r"\b(?:sudo|su|mount|chroot|curl|wget|ssh|docker|nc|nmap|kill|reboot|shutdown)\b"
                         r"|/(?:proc|sys|etc|root|home)/|/dev/(?!null\b)", script):
                content = "Command outside the local file exercise scope. Use only /work."
            else:
                result = docker("exec", self.cid, "/usr/bin/setpriv", "--no-new-privs", "timeout", "-k", "1", "12", "bash", "-c",
                                "ulimit -f 1024; (\n" + script + "\n) 2>&1 | head -c 8192", check=False)
                content = (result.stdout + result.stderr)[:8192].decode("utf8", "replace")
            if self.steps >= LIMIT:
                status = "task limit reached"
        elif name in ("answer_action", "finish_action"):
            ref = self.row["reference"]
            correct = (name == "finish_action" if ref["answer"] is None else
                       name == "answer_action" and args["answer"].strip() == ref["answer"])
            reward = float(correct and self.snapshot() == {k: ref[k] for k in ("files", "directories")})
            content, status = "Submitted.", "completed"
        else:
            raise ValueError(name)
        return dict(finish=status != "running", status=status, reward=reward,
                    messages=[dict(role="tool", tool_call_id=call["id"], content=content)])

    def close(self):
        docker("rm", "-f", self.cid, check=False)


def open_task(row):
    return Episode(row)


def verify(row):
    source = Path(__file__).with_name("solve.py").read_text(encoding="utf-8-sig")
    i = int(row["target_id"].split("-")[-1])
    for old in [False, True]:
        episode = open_task(row)
        try:
            if episode.snapshot() != row["initial"]:
                raise ValueError("OS reset mismatch")
            script = SNAPSHOT + source + f"\nINDEX={i}\nOLD={old}\n" + REPLAY
            response = episode.interact(dict(tool_calls=[dict(id="solve", function=dict(
                name="bash_action", arguments=json.dumps({"script": "python3 -I -B - <<'PY'\n" + script + "\nPY"})))]))
            output = response["messages"][0]["content"].strip()
            name, args = (("answer_action", {"answer": output}) if row["category"] == "query"
                          else ("finish_action", {"thought": "Done"}))
            if old:
                expected = row["reference"]["contrast"]
                if row["category"] == "query":
                    if output != expected:
                        raise ValueError(("wrong contrast", output, expected))
                else:
                    files = row["initial"]["files"].copy()
                    dirs = set(row["initial"]["directories"])
                    if isinstance(expected, dict):
                        files.update(expected)
                    else:
                        dirs.update(expected)
                    for p in expected:
                        dirs.update(str(d) for d in Path(p).parents if str(d) != ".")
                    if episode.snapshot() != dict(files=files, directories=sorted(dirs)):
                        raise ValueError("wrong contrast file tree")
            if row["category"] == "modify" and output:
                raise ValueError(output)
            result = episode.interact(dict(tool_calls=[dict(id="submit", function=dict(
                name=name, arguments=json.dumps(args)))]))
            if result["reward"] != float(not old):
                raise ValueError((row["target_id"], old, output, result))
        finally:
            episode.close()
    return dict(passed=True, image=IMAGE, reset=True, correct=1, contrast=0)
