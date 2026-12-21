import json
from zipfile import ZipFile

import pytest

from agentmemorybench.snapshots import Snapshots, slot
from scripts.migrate_xskill import OLD, PROTOCOL, migrate_run, read


@pytest.mark.parametrize("hit,keep", [(None, 8), (0, 0), (5, 4), (7, 7)])
def test_reuse_before_first_external_body(tmp_path, hit, keep):
    old, new = tmp_path / "old", tmp_path / "new"
    ck = old / "checkpoints"
    ck.mkdir(parents=True)
    store = old / "xskill"
    store.mkdir()
    limits = dict(split=32, cluster=20, edit=64)
    spec = dict(
        memory="xskill",
        task="alfworld",
        seed=1,
        history=2,
        model="agent",
        events=[dict(kind="execution")] * 10,
        xskill=dict(protocol=OLD, tool_call_limit=limits, llm_call_limit=limits),
    )
    (old / "manifest.json").write_text(json.dumps(spec))
    snapshots = Snapshots(old)
    for i in range(9):
        item = dict(record=dict(position=i, kind="execution", trace=f"{i}.json"))
        (old / f"{i}.json").write_text("{}")
        (ck / f"{i:06}.ready.json").write_text(json.dumps(item))
        if i == 8:
            break
        (ck / f"{i:06}.done.json").write_text(json.dumps(item))
        # A skill first published during this event still counts as external here.
        name = "update-config" if i == hit else "learned"
        calls = [dict(name=name, body_seen=i > 0 or i == hit)]
        (store / f"traj_{i:06}.json").write_text(json.dumps(dict(skill_calls=calls)))
        (store / f"traj_{i:06}.update.json").write_text(json.dumps(dict(published=[name])))
        with ZipFile(old / slot("xskill", i + 1), "w") as z:
            z.writestr("completed", str(i + 1))
        snapshots.record(item)
    result = migrate_run(old, new)
    assert result["reused"] == keep
    assert result["clean"] == (8 if hit is None else hit)
    assert read(old / "manifest.json") == spec
    assert read(new / "manifest.json")["xskill"]["tool_call_limit"]["split"] == 32
    assert len(list((new / "checkpoints").glob("*.done.json"))) == keep
    assert (new / f"checkpoints/{keep:06}.ready.json").is_file()
    assert not (new / f"xskill/traj_{keep:06}.update.json").exists()
    assert not (new / f"{keep + 1}.json").exists()
    if keep:
        with ZipFile(new / slot("xskill", keep)) as z:
            assert int(z.read("completed")) == keep
    restored = Snapshots(new)
    assert restored.data["protocol"] == PROTOCOL
    assert len(restored.data["points"]) == keep // 2
    assert migrate_run(old, new) == result
