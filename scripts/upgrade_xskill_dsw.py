"""Run on machine A from a separate v10 checkout. Leaves the v9 runs intact."""

import fcntl
import getpass
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, "/mnt/data/AgentMemoryBench")
import monitor

REPO = Path(__file__).resolve().parents[1]
WATCH = Path("/mnt/workspace/AMB-auto-stage2")
OPS = Path(monitor.__file__)
BASE = monitor.RUNS
DEST = BASE / "xskill-v10"


def controls():
    for file, changes in [
        (OPS, {"xskill-v9": "xskill-v10"}),
        (
            WATCH / "prepare_stage2.py",
            {
                "xskill-v9": "xskill-v10",
                '"xskill": WORKSPACE / "AMB-XSkill-v9/repo"': f'"xskill": Path("{REPO}")',
                '"ace": WORKSPACE / "AMB-128k"': f'"ace": Path("{REPO}")',
            },
        ),
    ]:
        text = file.read_text()
        updated = text
        for old, new in changes.items():
            if old not in updated and new not in updated:
                raise SystemExit(f"Check mapping manually: {file} {old}")
            updated = updated.replace(old, new)
        compile(updated, str(file), "exec")
        if text != updated:
            (monitor.STATE / (file.name + ".before-v10")).write_text(text)
            yield file, updated


def main():
    os.chdir(REPO)
    monitor.REPO = REPO
    os.environ.update(
        AMB_REPO_DIR=str(REPO),
        AMB_OUTPUT_ROOT=str(monitor.ROOT),
        DOCKER_HOST="unix:///var/docker/proxy/docker-proxy.sock",
        AMB_MEMORY_URL="http://10.10.0.28:18084/v1",
        AMB_JUDGE_URL="http://10.10.0.28:18083/v1",
    )
    for name in (".venv", ".venv-ace", ".venv-xskill"):
        if not Path(name).is_symlink() and not Path(name).exists():
            Path(name).symlink_to(Path("/mnt/workspace/AgentMemoryBench") / name)
    if sys.argv[1:] == ["apply"]:
        subprocess.run(
            [".venv/bin/python", "-u", "-m", "scripts.migrate_xskill", str(BASE)], check=True
        )
        changes = list(controls())
        with (monitor.STATE / "control.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if monitor.active("stage1-xskill"):
                raise SystemExit("XSkill already running")
            monitor.stop(["auto-stage2", "monitor"])
            for file, text in changes:
                file.write_text(text)
            # Load the updated destination mapping in a fresh process.
        os.execv(sys.executable, [sys.executable, "-B", __file__, "launch"])
    if sys.argv[1:] == ["launch"]:
        if monitor.destination("xskill") != DEST or not (DEST / "stage1/migration.json").exists():
            raise SystemExit("Missing migration or monitor mapping")
        with (monitor.STATE / "control.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            monitor.launch("stage1", ["xskill"])
            if not monitor.active("auto-stage2"):
                monitor.spawn(
                    "auto-stage2",
                    [sys.executable, "-B", "-u", str(WATCH / "auto_stage2.py"), "watch"],
                    dict(os.environ),
                )
        return
    if sys.argv[1:]:
        raise SystemExit("Run without arguments")
    monitor.STATE.mkdir(exist_ok=True, parents=True)
    if monitor.active("upgrade-v10") or monitor.active("stage1-xskill"):
        raise SystemExit("Migration or XSkill is running")
    list(controls())
    if not (BASE / "ace/stage1/batch.json").exists():
        raise SystemExit("Missing ACE Stage 1")
    for stage in ("stage1", "stage2"):
        source = (
            BASE / "xskill-v9" / stage
            if stage == "stage1"
            else monitor.ROOT / "stage2-plans" / stage
        )
        subprocess.run(
            [
                "bash",
                "scripts/run.sh",
                stage,
                "--memory",
                "xskill",
                "--output",
                str(DEST),
                "--plans-from",
                str(source),
                "--plan-only",
            ],
            check=True,
        )
    expected = {f"balanced-5/seed-{s}/locomo-{h}" for s in (1, 2, 3) for h in (2, 6)}
    for root in (DEST, BASE / "ace"):
        batch = json.loads((root / "stage2/batch.json").read_bytes())
        if len(batch["streams"]) != 6 or set(batch["streams"]) != expected:
            raise SystemExit(f"Unexpected Stage 2 plans: {root}")
    key = getpass.getpass("Machine B vLLM key: ").strip()
    if not key:
        raise SystemExit("Missing key")
    http = build_opener(ProxyHandler({}))
    for role, model in (("MEMORY", "Qwen/Qwen3.5-9B"), ("JUDGE", "Qwen/Qwen3-14B")):
        req = Request(
            os.environ[f"AMB_{role}_URL"] + "/models", headers={"Authorization": "Bearer " + key}
        )
        with http.open(req, timeout=15) as response:
            if model not in {row["id"] for row in json.load(response)["data"]}:
                raise SystemExit(f"Expected {model}")
    os.environ.update(AMB_MEMORY_API_KEY=key, AMB_JUDGE_API_KEY=key)
    with (monitor.STATE / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        monitor.launch("stage1", ["ace"])
        if not monitor.active("upgrade-v10"):
            monitor.spawn(
                "upgrade-v10", [sys.executable, "-B", "-u", __file__, "apply"], dict(os.environ)
            )


if __name__ == "__main__":
    main()
