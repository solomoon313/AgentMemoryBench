"""Run in Linux with python -m tests.queue_linux or PYTHONPATH=. python tests/queue_linux.py."""

import tempfile
import sys
import time
import subprocess
import os
from pathlib import Path
from scripts import queue_e9 as q

with tempfile.TemporaryDirectory() as tmp:
    q.BASE = q.OPS = Path(tmp)
    env = os.environ.copy()
    env["AMB_JUDGE_API_KEY"] = "mock"
    env["AMB_MEMORY_API_KEY"] = "mock"
    paths = []

    def command(m, e, mode, limit):
        paths.append((m, e))
        cmd = [
            sys.executable,
            "-c",
            "import sys,time;time.sleep(.25);sys.exit(int(sys.argv[1]))",
            str(int((m, e) == ("streamicl", "db"))),
            "scripts.transfer",
            "--memory",
            m,
            "--environment",
            e,
        ]
        return cmd, env

    q.command = command
    done = q.output("none", "db")
    done.mkdir(parents=True)
    (done / "status.md").write_text("COMPLETED 351/351 ETA -")
    held = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time;time.sleep(25)",
            "scripts.transfer",
            "--memory",
            "none",
            "--environment",
            "os",
        ]
    )
    try:
        sys.argv = [
            "queue",
            "run",
            "--methods",
            "none",
            "streamicl",
            "chunk-rag",
            "--envs",
            "db",
            "os",
            "kg",
            "--jobs",
            "2",
            "--per-method",
            "1",
            "--per-env",
            "1",
        ]
        seen = []
        sleep = time.sleep

        def sample(seconds):
            sleep(0.08)
            busy = q.active() - {("none", "os")}
            seen.append(len(busy))
            assert len(busy) <= 2 and len({m for m, e in busy}) == len(busy) == len(
                {e for m, e in busy}
            )

        q.time.sleep = sample
        try:
            q.main()
        except SystemExit as ex:
            assert "streamicl" in str(ex) and "db" in str(ex)
        else:
            raise AssertionError("Missing failure")
        assert max(seen) == 2 and len(set(paths)) == len(paths) == 7
        assert ("none", "os") not in paths and ("none", "db") not in paths
        print("PASS linux queue")
    finally:
        held.terminate()
        held.wait()
