"""Isolated E9 environments. Never register tasks with the online controller."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4
from .session import Session
from . import TASKS

# Only reviewed adapter code enters this process. Redirect library chatter to stderr.
BOOT = """
import json,sys,os,traceback
from pathlib import Path
out=os.fdopen(os.dup(1),'w')
os.dup2(2,1)
import types
native=types.ModuleType("native")
sys.modules["native"]=native
native.__file__,code=json.loads(sys.stdin.readline())
exec(compile(code,native.__file__,"exec"),vars(native))
episode=None
for line in sys.stdin:
    op,value=json.loads(line)
    try:
        if op=="shutdown" and episode is None:
            # All replies have been flushed. Skip JVM teardown in the disposable worker.
            os._exit(0)
        if op=="open":
            episode=native.open_task(value)
            data=episode.initial
        elif op=="step":
            data=episode.interact(value)
        elif op=="close":
            episode.close()
            episode=None
            data=None
        elif op=="verify":
            data=native.verify(value)
        else:
            raise ValueError(op)
        print(json.dumps({"data":data}),file=out,flush=True)
    except Exception as exc:
        traceback.print_exc()
        print(json.dumps({"error":str(exc)[:500]}),file=out,flush=True)
"""


class Worker:
    """One native runtime per domain. One fresh environment per probe."""

    def __init__(self, domain, adapters):
        self.domain = domain
        self.base_url = "isolated-e9"
        self.task = TASKS[domain]
        path = Path(adapters) / domain / "native.py"
        if domain in ("db", "os"):
            command = [os.getenv("E9_PYTHON", sys.executable), "-u", "-c", BOOT]
        else:
            image = os.getenv(f"E9_{domain.upper()}_IMAGE", f"agentmemorybench/{domain}:1.0")
            network = (
                os.getenv("E9_KG_NETWORK", "agentmemorybench_default") if domain == "kg" else "none"
            )
            command = [
                "docker",
                "run",
                "--pull=never",
                "--rm",
                "-i",
                "--network",
                network,
                "--entrypoint",
                "python3",
                image,
                "-u",
                "-c",
                BOOT,
            ]
        code = path.read_text(encoding="utf-8-sig")
        self.proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf8",
            env={
                k: v
                for k, v in os.environ.items()
                if not k.endswith(("API_KEY", "TOKEN")) and k != "AMB_SERVICES_JSON"
            },
        )
        self.send([str(path.resolve()) if domain in ("db", "os") else "/tmp/e9/native.py", code])

    def send(self, data):
        print(json.dumps(data), file=self.proc.stdin, flush=True)

    def request(self, op, value):
        self.send([op, value])
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"{self.domain} adapter exited during {op}; inspect stderr")
        result = json.loads(line)
        if "error" in result:
            if op == "verify":
                return dict(passed=False, error=result["error"])
            raise RuntimeError(result["error"])
        return result["data"]

    def close(self):
        if self.domain == "webshop" and self.proc.poll() is None:
            self.send(["shutdown", None])
        self.proc.stdin.close()
        self.proc.stdout.close()
        if self.domain != "webshop":
            self.proc.wait(timeout=30)
            return
        try:
            status = self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{self.domain} worker did not exit within 30s") from exc
        if status:
            raise RuntimeError(f"{self.domain} worker exited with status {status}")

    def list_workers(self):
        return [self.task]

    def get_indices(self, task):
        return [self.row["target_id"]]

    @contextmanager
    def start_sample(self, task, index):
        session = Session(self, uuid4().hex, task, index)
        session.initial = self.request("open", self.row)
        try:
            if self.row["prompt"] not in session.messages[-1]["content"]:
                raise ValueError(f"Missing transfer instruction in {index}")
            yield session
        finally:
            self.request("close", None)
            session.closed = True

    def interact(self, sid, message):
        return self.request("step", message)
