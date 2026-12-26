"""DSW Linux scheduler. One writer per method/environment or online QA suite."""

import argparse
from collections import Counter
import getpass
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BASE = Path(os.getenv("E9_BASE", "/mnt/data/AgentMemoryBench/outputs/qwen38-27b"))
OPS = Path(os.getenv("E9_OPS", "/mnt/workspace/amb-ops"))
METHODS = "streamicl chunk-rag recent-context mem0 awm everos ace reme xskill none oracle".split()
DOMAINS = "locomo db os kg alfworld webshop".split()
ONLINE = ["single", "stage1", "stage2"]
MEMORY = {"mem0", "awm", "everos", "ace", "reme", "xskill"}


def active():
    found = set()
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = p.read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if "--plan-only" in argv or "--report-only" in argv:
            continue
        if "scripts.transfer" in argv and "--memory" in argv:
            m = argv[argv.index("--memory") + 1]
            for e in (
                [argv[argv.index("--environment") + 1]]
                if "--environment" in argv
                else DOMAINS
            ):
                found.add((m, e))
        if "scripts.oracle_qa" in argv and "--suite" in argv:
            found.add(("oracle", argv[argv.index("--suite") + 1]))
    return found


def output(m, e):
    if e in ONLINE:
        return BASE / "online/fixed/oracle-qa-v1" / e
    return BASE / "transfer" / ("e9-os-v2" if e == "os" else "e9") / "runs" / m / e


def command(m, e, mode, limit):
    env = os.environ.copy()
    for key in ("E9_OUT", "E9_SOURCE", "E9_DATA"):
        env.pop(key, None)
    if m not in MEMORY:
        env.pop("AMB_MEMORY_API_KEY", None)
    if e not in ONLINE and e != "locomo":
        env.pop("AMB_JUDGE_API_KEY", None)
    if m == "everos":
        env["AMB_EVEROS_REPLAY_CLOSE"] = "sqlite"
    if e in ONLINE:
        baseline = "baselines/none" if e == "single" else "b012"
        src = env.get("AMB_ORACLE_" + e.upper(), str(BASE / "online/fixed" / baseline / e))
        cmd = [
            "bash",
            "scripts/run.sh",
            "oracle-qa",
            "--memory",
            "oracle",
            "--suite",
            e,
            "--source",
            src,
            "--output",
            str(output(m, e).parent),
        ]
        if mode == "plan":
            cmd.append("--plan-only")
    else:
        env["E9_OUT"] = str(output(m, e).parents[2])
        cmd = [
            "bash",
            "scripts/e9.sh",
            "plan" if mode == "plan" else "run",
            m,
            "--environment",
            e,
        ]
    if mode == "smoke":
        cmd.extend(["--limit", str(limit)])
    return cmd, env


def main():
    import fcntl

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["plan", "smoke", "run"])
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=[])
    ap.add_argument("--envs", nargs="+", choices=DOMAINS, default=DOMAINS)
    ap.add_argument("--online", nargs="+", choices=ONLINE, default=[])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--per-method", type=int, default=2)
    ap.add_argument("--per-env", type=int, default=1)
    ap.add_argument("--limit", type=int, default=1, help="New probes per smoke unit")
    ap.add_argument("--detach", action="store_true")
    a = ap.parse_args()
    todo = [("oracle", e) for e in a.online]
    todo.extend(
        (m, e) for e in a.envs for m in a.methods if m != "oracle" or e == "locomo"
    )
    todo = list(dict.fromkeys(todo))
    if not todo or min(a.jobs, a.per_method, a.per_env, a.limit) < 1:
        ap.error("Select work and positive limits")
    os.umask(0o077)
    OPS.mkdir(parents=True, exist_ok=True)
    if a.mode != "plan":
        for key, needed in [
            ("AMB_JUDGE_API_KEY", any(e in ONLINE or e == "locomo" for m, e in todo)),
            ("AMB_MEMORY_API_KEY", any(m in MEMORY for m, e in todo)),
        ]:
            if needed and not os.getenv(key):
                os.environ[key] = getpass.getpass(key + ": ")
                if not os.environ[key]:
                    ap.error("Empty credential")
    if a.detach:
        path = OPS / f"e94-queue-{time.time_ns()}.log"
        with path.open("w") as log:
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "scripts.queue_e9",
                    *(x for x in sys.argv[1:] if x != "--detach"),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print("QUEUE", child.pid, path)
        return
    lock = (OPS / "e94.queue.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        ap.error("E9.4 queue already active; submit one combined queue")
    running = {}
    failed = []
    drain = False

    def finish_active(signum, frame):
        nonlocal drain
        drain = True

    signal.signal(signal.SIGUSR1, finish_active)
    while todo or running:
        if drain and todo:
            print("DRAIN", len(todo), "units not started", flush=True)
            todo.clear()
        for key, proc in list(running.items()):
            code = proc.poll()
            if code is not None:
                del running[key]
                if code:
                    failed.append(key)
                print("EXIT", *key, code, flush=True)
                if a.mode == "plan" or code:
                    path = OPS / f"e94-{key[0]}-{key[1]}.log"
                    print(
                        path.read_text(errors="replace").splitlines()[-1][:300],
                        flush=True,
                    )
        if todo and len(running) < a.jobs:
            live = active()
            mc = Counter(m for m, e in running)
            ec = Counter(e for m, e in running)
            for m, e in todo.copy():
                if drain or len(running) >= a.jobs:
                    break
                key = m, e
                if key in live:
                    todo.remove(key)
                    print("SKIP active", m, e, flush=True)
                    continue
                if mc[m] >= a.per_method or ec[e] >= a.per_env:
                    continue
                todo.remove(key)
                status = output(m, e) / "status.md"
                if (
                    a.mode != "plan"
                    and status.exists()
                    and status.read_text().startswith("COMPLETED ")
                ):
                    print("SKIP completed", m, e, flush=True)
                    continue
                cmd, env = command(m, e, a.mode, a.limit)
                path = OPS / f"e94-{m}-{e}.log"
                with path.open("a") as log:
                    print(time.strftime("%F %T"), a.mode, m, e, file=log, flush=True)
                    proc = subprocess.Popen(
                        cmd,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                print("START", m, e, proc.pid, path, flush=True)
                running[key] = proc
                mc[m] += 1
                ec[e] += 1
        if running:
            time.sleep(2)
    if failed:
        sys.exit(f"Check logs: {failed}")
    print("QUEUE FINISHED")


if __name__ == "__main__":
    main()
