"""Run with pytest. The fixture uses only synthetic counters and dummy identifiers."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("paired_e9.py")
if not SCRIPT.exists():
    SCRIPT = SCRIPT.parent.parent / "scripts/paired_e9.py"


def setup_case(tmp_path):
    slug = "balanced-5/seed-1/locomo-2"
    base = tmp_path / "base"
    data = tmp_path / "data"
    run = base / "online/fixed/b012/stage2/runs" / slug
    root = base / "transfer/e9/runs/none/db"
    for folder in (data, run, root / slug / "100"):
        folder.mkdir(parents=True)

    def write(path, obj):
        path.write_text(json.dumps(obj), encoding="utf8")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    ids = ["dbbench-std/1", "dbbench-std/2", "dbbench-std/3"]
    sh = write(data / "sources.json", {slug: dict(zip([1, 3, 4], ids))})
    write(data / "accepted.json", ["db-a"])
    targets = [
        dict(environment="db", source_ids=ids[:2], target_id="db-a"),
        dict(environment="db", source_ids=ids[2:], target_id="db-b"),
    ]
    path = data / "targets.jsonl"
    path.write_text("\n".join(map(json.dumps, targets)), encoding="utf8")
    mh = write(run / "manifest.json", dict(memory="none", task="balanced-5", seed=1, history=2))
    events = [
        dict(
            kind="execution",
            position=p,
            task="dbbench-std",
            index=i,
            reward=i % 2,
            actions=i,
            cost=dict(agent_tokens=None if i == 2 else 30),
        )
        for i, p in enumerate((1, 3, 4), 1)
    ]
    (run / "events.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf8")
    jobs = [dict(stream=slug, target_id="db-a", sources=[1, 3], mark=m) for m in (40, 60, 80, 100)]
    write(
        root / "plan.json",
        dict(
            method="none",
            data=hashlib.sha256(path.read_bytes()).hexdigest(),
            sources=sh,
            runs={slug: dict(run_sha256=mh)},
            jobs=jobs,
        ),
    )
    result = root / slug / "100/db-a.json"
    write(
        result,
        dict(
            **jobs[-1],
            environment="db",
            method="none",
            source_ids=ids[:2],
            reward=1,
            record=dict(reward=1, actions=3, written=False),
            cost=dict(agent_tokens=20),
        ),
    )
    return [
        sys.executable,
        str(SCRIPT),
        "--base",
        str(base),
        "--data",
        str(data),
        "--out",
        str(tmp_path / "out"),
    ], result


def test_partial_numeric_export(tmp_path):
    args, result = setup_case(tmp_path)
    before = result.read_bytes()
    subprocess.run(args, check=True)
    assert result.read_bytes() == before
    stats = json.loads((tmp_path / "out/summary.json").read_bytes())["db"]
    assert stats["excluded"]["n"] == 1 and stats["selected"]["n"] == 2
    assert stats["first"]["planned"] == 1 and stats["first"]["observed"] == 0
    assert stats["all_probes"]["planned"] == 4
    assert stats["all_probes"]["success"]["delta"] == 0.5
    assert stats["all_probes"]["actions"]["delta"] == 1.5
    assert stats["all_probes"]["agent_tokens"]["n"] == 0
    assert subprocess.run(args, capture_output=True).returncode


@pytest.mark.parametrize("key,bad", [("sources", [3, 1]), ("method", "oracle"), ("mark", 60)])
def test_reject_invalid_bindings(tmp_path, key, bad):
    args, result = setup_case(tmp_path)
    row = json.loads(result.read_bytes())
    row[key] = bad
    result.write_text(json.dumps(row), encoding="utf8")
    proc = subprocess.run(args, capture_output=True, text=True)
    assert proc.returncode and "Mismatch in" in proc.stderr
    assert not (tmp_path / "out").exists()
