"""B6 online XSkill. Only published skills enter the next Claude workspace."""

import json
import os
import shutil
import subprocess
import sys
import time
from hashlib import sha256
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from zipfile import ZIP_DEFLATED, ZipFile

from ... import siliconflow
from ...services import MEMORY
from ..base import MemoryEvent, MemoryUsage
from .trajectory import convert, recover_from_proxy

REVISION = "4cc4bf1f6ab8a132ee4114215588621a4278280c"
PROTOCOL = "xskill-native-online-v12"
LIMITS = {"split": 32, "cluster": 20, "edit": 64}
UPDATE_TIMEOUT = 1800
OUTPUT_LIMIT = 4096
PHASES = ("split", "cluster", "edit")
METRICS = tuple(
    f"{phase}_{field}"
    for phase in PHASES
    for field in ("calls", "tokens", "elapsed_s", "forced_finals", "output_cap", "length_finishes")
) + (
    "cluster_missing_skill_reads",
    "skills_published",
    "skill_available_targets",
    "skill_invoked_targets",
    "skill_loaded_targets",
    "skill_invocations",
    "skill_loads",
)


def progress_file(run):
    # Local to the batch host. Avoid appending individual model calls on OSS.
    key = sha256(str(run.resolve()).encode()).hexdigest()[:24]
    return Path(gettempdir()) / f"amb-xskill-{key}.jsonl"


class XSkill:
    def __init__(self, ctx):
        self.slots = ctx.slots
        self.model = MEMORY.get("model", ctx.plan["model"])
        self.key = siliconflow.api_key("XSkill")
        self.store = ctx.run / "xskill"
        self.store.mkdir(exist_ok=True)
        self._restore(len(ctx.completed))

    def _restore(self, count):
        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.skills_dir = self.root / "published"
        self.skills_dir.mkdir()
        if count:
            with ZipFile(self.store / f"slot-{count % 2}.zip") as z:
                if int(z.read("completed")) != count:
                    raise ValueError("XSkill snapshot does not match completed events")
                z.extractall(self.root)
            for name in json.loads((self.root / "main.json").read_text(encoding="utf8")):
                self._publish(name)

    def _publish(self, name):
        source = self.root / "skills" / name
        target = self.skills_dir / name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(".*"))

    def close(self):
        self.tmp.cleanup()

    def update(self, event: MemoryEvent, *, usage: MemoryUsage):
        i = event.position
        name = f"traj_{i:06d}"
        receipt = self.store / f"{name}.update.json"
        if receipt.exists():
            # Learning finished, but the runner stopped before writing .done.json.
            info = json.loads(receipt.read_text(encoding="utf8"))
            self.close()
            self._restore(i + 1)
            for pair in info["tokens"]:
                usage.add_llm(*pair)
            usage.actual_writes = len(info["published"])
            return info.get("metrics")
        if event.kind == "session":
            source = "locomo_session"
            raw = json.dumps(dict(type="user", message=dict(content=event.messages[0]["content"])))
        elif event.native_log.is_file():
            source = "claude_code_session_jsonl"
            raw = event.native_log.read_text(encoding="utf8")
        else:
            source = "messages-v1"
            raw = recover_from_proxy(
                event.native_log.with_suffix(".json"), event.messages[0]["content"]
            )
        published = {p.name for p in self.skills_dir.iterdir() if (p / "SKILL.md").is_file()}
        md, meta = convert(raw, reward=event.feedback, published=published)
        meta["source"] = source
        if not meta.get("query"):
            raise ValueError("XSkill trajectory has no user request")
        trajectories = self.root / "trajectories"
        trajectories.mkdir(exist_ok=True)
        (trajectories / f"{name}.md").write_text(md, encoding="utf8", newline="\n")
        (trajectories / f"{name}.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf8"
        )
        try:
            info = self._learn(name)
            for pair in info["tokens"]:
                usage.add_llm(*pair)
            if info.get("account_error"):
                raise siliconflow.AccountPaused(info["account_error"])
            if info.get("error"):
                raise RuntimeError(info["error"])
            usage.actual_writes = len(info["published"])
            before = time.monotonic()
            for suffix in (".md", ".json"):
                shutil.copyfile(trajectories / (name + suffix), self.store / (name + suffix))
            for skill in info["published"]:
                self._publish(skill)
            self._snapshot(i + 1)
            shutil.copyfile(self.root / "result.json", receipt)
            usage.snapshot_elapsed_s = time.monotonic() - before
            return info["metrics"]
        except Exception:
            self.close()
            self._restore(i)
            raise

    def _snapshot(self, count):
        archive = self.root / "snapshot.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            z.writestr("completed", str(count))
            z.write(self.root / "main.json", "main.json")
            for directory in (self.root / "trajectories", self.root / "skills"):
                for p in directory.rglob("*"):
                    if p.is_file() and not p.name.startswith(".atom_"):
                        z.write(p, p.relative_to(self.root))
        shutil.copyfile(archive, self.store / f"slot-{count % 2}.zip")

    def _learn(self, name):
        # A child process confines XSkill's global registry and SQLite handles to this event.
        home = self.root / "home"
        home.mkdir(exist_ok=True)
        env = {
            k: os.environ[k]
            for k in "PATH SYSTEMROOT TEMP TMP TMPDIR LANG".split()
            if k in os.environ
        }
        env.update(
            HOME=str(home),
            USERPROFILE=str(home),
            AGNO_TELEMETRY="false",
            PYTHONUTF8="1",
            **{siliconflow.key_name("XSkill"): self.key},
            XSKILL_MODEL=self.model,
        )
        if MEMORY:
            env["AMB_SERVICES_JSON"] = json.dumps({"memory": MEMORY})
        live = progress_file(self.store.parent)
        env["AMB_XSKILL_PROGRESS"] = str(live)
        with self.slots if self.slots is not None else nullcontext():
            live.unlink(missing_ok=True)
            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "agentmemorybench.memories.xskill.learn",
                        str(self.root),
                        name,
                    ],
                    env=env,
                    capture_output=True,
                    encoding="utf8",
                    timeout=UPDATE_TIMEOUT,
                )
            finally:
                if live.exists():
                    shutil.copyfile(live, self.store / f"{name}.{time.time_ns()}.calls.jsonl")
                    live.unlink(missing_ok=True)
        if result.returncode:
            raise RuntimeError(siliconflow.redact(result.stderr[-800:]))
        return json.loads((self.root / "result.json").read_text(encoding="utf8"))
