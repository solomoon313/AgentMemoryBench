"""Prepare and run the paired E4-A controls on machine A using its existing monitor."""

import argparse
import fcntl
import getpass
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, "/mnt/data/AgentMemoryBench")
import monitor

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "start", "status", "stop"])
    parser.add_argument("methods", nargs="*")
    args = parser.parse_args()
    methods = args.methods or ["mem0", "awm"]
    if not set(methods) <= {"mem0", "awm", "everos", "reme"}:
        parser.error("Choose mem0, awm, everos or reme")
    if args.action == "status":
        for m in methods:
            print(m, "PID", monitor.active("single-" + m))
            print("\n".join(monitor.status(m, "single").splitlines()[:19]))
        return
    monitor.STATE.mkdir(parents=True, exist_ok=True)
    if args.action == "stop":
        with (monitor.STATE / "control.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return monitor.stop(["single-" + m for m in methods])

    monitor.REPO = REPO
    os.environ.update(
        AMB_REPO_DIR=str(REPO),
        AMB_OUTPUT_ROOT=str(monitor.ROOT),
        AMB_MEMORY_URL="http://10.10.0.28:18084/v1",
        AMB_JUDGE_URL="http://10.10.0.28:18083/v1",
        DOCKER_HOST="unix:///var/docker/proxy/docker-proxy.sock",
    )
    for env in [".venv", *(".venv-" + m for m in methods if m != "awm")]:
        link = REPO / env
        if not link.is_symlink() and not link.exists():
            link.symlink_to(Path("/mnt/workspace/AgentMemoryBench") / env)
    plans = {}
    for method in methods:
        dest = monitor.destination(method)
        if not monitor.status(method, "stage1").startswith("# AgentMemoryBench · COMPLETED"):
            raise SystemExit(f"{method} Stage 1 is incomplete")
        subprocess.run(
            [
                "bash",
                "scripts/run.sh",
                "single",
                "--memory",
                method,
                "--output",
                str(dest),
                "--plan-only",
            ],
            cwd=REPO,
            check=True,
        )
        root = dest / "single"
        index = json.loads((root / "batch.json").read_bytes())
        counts = Counter()
        for slug in index["streams"]:
            plan = json.loads((root / "plans" / slug / "manifest.json").read_bytes())
            counts.update(e["kind"] for e in plan["events"])
            for event in plan["events"]:
                if method in ("everos", "reme") and event["kind"] == "execution":
                    event.pop("source_session")
                    event.pop("source_offset")
            if method in ("everos", "reme"):
                ref = monitor.destination("mem0") / "single/plans" / slug
                if (
                    plan != json.loads((ref / "manifest.json").read_bytes())
                    or (ref / "questions.jsonl").read_bytes()
                    != (root / "plans" / slug / "questions.jsonl").read_bytes()
                ):
                    raise SystemExit(f"{method}: mismatch with Mem0 Single at {slug}")
            if slug in plans and plans[slug] != plan:
                raise SystemExit(f"Unmatched plans: {slug}")
            plans[slug] = plan
        if len(index["streams"]) != 36 or counts != Counter(session=189, qa=597, execution=2985):
            raise SystemExit(f"{method} unexpected plan counts: {counts}")
        print("PASS", method, counts, "jobs/memory/judge", monitor.LIMITS[method], flush=True)
    if args.action == "plan":
        return
    key = getpass.getpass("Machine B vLLM key: ").strip()
    if not key:
        raise SystemExit("Missing key")
    http = build_opener(ProxyHandler({}))
    for role, model in (("MEMORY", "Qwen/Qwen3.5-9B"), ("JUDGE", "Qwen/Qwen3-14B")):
        url = os.environ[f"AMB_{role}_URL"] + "/models"
        req = Request(url, headers={"Authorization": "Bearer " + key})
        with http.open(req, timeout=15) as response:
            if model not in {row["id"] for row in json.load(response)["data"]}:
                raise SystemExit(f"Expected {model}")
    os.environ.update(AMB_MEMORY_API_KEY=key, AMB_JUDGE_API_KEY=key)
    with (monitor.STATE / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        monitor.launch("single", methods)


if __name__ == "__main__":
    main()
