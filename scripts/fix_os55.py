"""Patch the running OS worker's sample 55 setup and verify it without an agent."""

import json
import subprocess
import time

from agentmemorybench.environments import Controller

WORKER = "agentmemorybench-os-interaction-std-1"
DATA = "/app/data/os_interaction/data/6/new.json"
QUESTION = "Why can't I use sudo?? fix it."
SETUP = "if command -v sudo >/dev/null; then apt-get remove -y sudo || exit 1; fi; ! command -v sudo >/dev/null"


def patch(raw: str) -> str:
    rows = json.loads(raw)
    if rows[-1]["description"] != QUESTION:
        raise ValueError("Unexpected OS task file. Nothing changed.")
    code = rows[-1]["create"]["init"]["code"]
    if code == SETUP:
        return raw
    if code != "apt remove sudo":
        raise ValueError(f"Unexpected setup for OS #55: {code!r}")
    rows[-1]["create"]["init"]["code"] = SETUP
    return json.dumps(rows, ensure_ascii=False, indent=2) + "\n"


def main():
    controller = Controller()
    if controller.list_sessions():
        raise SystemExit("Stop the benchmark and wait for active sessions to finish first.")
    raw = subprocess.check_output(["docker", "exec", WORKER, "cat", DATA], encoding="utf-8")
    updated = patch(raw)
    if updated != raw:
        subprocess.run(
            [
                "docker",
                "exec",
                "-i",
                WORKER,
                "python",
                "-c",
                "import sys, pathlib; p=pathlib.Path(sys.argv[1]); "
                "p.with_suffix('.before-os55').write_bytes(p.read_bytes()); "
                "p.write_bytes(sys.stdin.buffer.read())",
                DATA,
            ],
            input=updated.encode(),
            check=True,
        )
        subprocess.run(["docker", "restart", WORKER], check=True)
    else:
        print("OS #55 setup already patched.")
    for _ in range(60):
        time.sleep(1)
        workers = controller.list_workers().get("os-std", {}).get("workers", {})
        if any(w["status"] == "ALIVE" and not w.get("stale") for w in workers.values()):
            break
    else:
        raise SystemExit("OS worker failed to register. Check docker logs " + WORKER)
    with controller.start_sample("os-std", 55) as session:
        if QUESTION not in session.messages[-1]["content"]:
            raise RuntimeError("Unexpected task at OS #55. Check worker sample ordering.")
        if not any(t["function"]["name"] == "bash_action" for t in session.tools):
            raise RuntimeError("OS worker supplied no bash_action tool.")
    for _ in range(30):
        if session.session_id not in controller.list_sessions():
            print("PASS os-std[55] | prompt + tools ready | session released | no model calls")
            return
        time.sleep(1)
    raise RuntimeError("OS probe session was not released")


if __name__ == "__main__":
    main()
