"""Five E8 read points per resumable stream, independent of resume slots."""

import json
import shutil
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .memories.registry import METHODS
from .memories.runtime import StreamContext

INDEXED = {"streamicl", "chunk-rag", "recent-context", "awm"}
ARCHIVED = {"mem0", "everos", "reme", "xskill"}


def boundaries(events):
    """Map percent to (completed targets, completed events), including trailing sessions."""
    ends = [i for i, e in enumerate(events, 1) if e["kind"] != "session"]
    if not ends:
        return {}
    result = {}
    for k in range(1, 6):
        n = (len(ends) * k + 4) // 5
        result[f"{k * 20:03d}"] = (n, len(events) if k == 5 else ends[n - 1])
    return result


def digest(path):
    checksum = sha256()
    with path.open("rb") as f:
        while block := f.read(1024 * 1024):
            checksum.update(block)
    return checksum.hexdigest()


def index_state(item):
    # No scores, references or later entries are needed to rebuild the index.
    state = {"entries": item["entries"]}
    if "awm_candidate" in item:
        state["awm_candidate"] = item["awm_candidate"]
    return state


def slot(memory, count):
    return Path("xskill" if memory == "xskill" else "memory") / f"slot-{count % 2}.zip"


class Snapshots:
    def __init__(self, run):
        self.run = run
        self.path = run / "snapshots" / "manifest.json"
        raw = (run / "manifest.json").read_bytes()
        self.spec = spec = json.loads(raw)
        self.memory = spec["memory"]
        self.total = len(spec["events"])
        self.ends = boundaries(spec["events"])
        self.prefix = sha256()
        self.data = {key: spec[key] for key in ("memory", "model", "task", "seed", "history")}
        self.data.update(
            run_sha256=sha256(raw).hexdigest(),
            protocol=spec.get(self.memory, {}).get("protocol"),
            points={},
        )
        if self.path.exists():
            saved = json.loads(self.path.read_bytes())
            if saved["run_sha256"] != self.data["run_sha256"]:
                raise ValueError(f"Snapshot run manifest changed: {run}")
            self.data = saved

    def record(self, item, *, verify=False):
        count = item["record"]["position"] + 1
        if self.memory in INDEXED:
            self.prefix.update(json.dumps(index_state(item), sort_keys=True).encode())
        for mark, (targets, end) in self.ends.items():
            if end != count:
                continue
            points = self.data["points"]
            point = dict(targets=targets, completed=count)
            if self.memory in INDEXED:
                point.update(source="checkpoints", sha256=self.prefix.hexdigest())
            elif self.memory == "ace":
                path = self.run / "playbook" / f"{count - 1:06d}.json"
                point.update(source=path.relative_to(self.run).as_posix(), sha256=digest(path))
            elif self.memory in ARCHIVED:
                path = self.path.parent / mark / "state.zip"
                if mark not in points and not verify:
                    source = self.run / slot(self.memory, count)
                    with ZipFile(source) as z:
                        if int(z.read("completed")) != count:
                            raise ValueError(
                                f"Cannot recover overwritten snapshot {mark} at {self.run}"
                            )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, path)
                point.update(source=path.relative_to(self.run).as_posix(), sha256=digest(path))
            elif self.memory != "none":
                raise ValueError(f"Unknown snapshot method {self.memory}")
            if mark in points or verify:
                if point != points.get(mark):
                    raise ValueError(f"Missing or inconsistent snapshot {mark} at {self.run}")
                continue
            points[mark] = point
            self.path.parent.mkdir(exist_ok=True)
            pending = self.path.with_suffix(".tmp")
            pending.write_text(json.dumps(self.data, indent=2), encoding="utf8")
            pending.replace(self.path)


@contextmanager
def snapshot_view(ctx: StreamContext, percent: int):
    """Yield only a search callable or published skill directory, never the live bank."""
    series = Snapshots(ctx.run)
    mark = f"{percent:03d}"
    point = series.data["points"][mark]
    count = point["completed"]
    if series.ends[mark] != (point["targets"], count):
        raise ValueError(f"Wrong snapshot boundary at {mark}")
    method = METHODS[series.memory]
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        completed = []
        if series.memory in INDEXED:
            for i in range(count):
                item = json.loads((ctx.run / "checkpoints" / f"{i:06d}.done.json").read_bytes())
                if item["record"]["position"] != i:
                    raise ValueError(f"Unexpected checkpoint position at {i}")
                series.record(item, verify=True)
                completed.append(index_state(item))
        else:
            series.record({"record": {"position": count - 1}}, verify=True)
            if "source" in point:
                destination = (
                    work / slot(series.memory, count)
                    if series.memory in ARCHIVED
                    else work / point["source"]
                )
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ctx.run / point["source"], destination)
            completed = [{} for _ in range(count)]
        plan = dict(series.spec, events=series.spec["events"][:count])
        with method.open(replace(ctx, run=work, plan=plan, completed=completed)) as bank:
            if method.access == "skill":
                yield bank.skills_dir
                return

            def search(query, *, usage):
                # Replay sees the entire frozen prefix, including events after the original question.
                return bank.search(replace(query, position=count), usage=usage)

            yield search
