import json
from hashlib import sha256
import pytest
from scripts.export_match import collect, injected, METHODS, PREFIX, SEP


def test_injected_boundaries():
    text = "a\n\nb"
    t = dict(initial=dict(messages=[dict(content=PREFIX + text + SEP + "task")]))
    r = dict(
        record=dict(injected_chars=len(text), injected_items=1),
        candidates=[dict(content=text, source_positions=[8]), dict(content="not visible")],
    )
    assert injected(r, t) == [dict(text=text, positions=[8], partial=False, rank=1)]
    r["candidates"][0]["content"] += "suffix"
    assert injected(r, t)[0]["partial"]
    r["candidates"][0]["content"] = "different"
    with pytest.raises(ValueError):
        injected(r, t)


def test_group(tmp_path):
    job = dict(stream="balanced-5/seed-1/locomo-2", mark=100, target_id="db-dba-001", sources=[2])
    sig = None
    for m in METHODS:
        d = (
            tmp_path
            / ("dev-1227" if m == "none" else "match-1227")
            / "dba/runs/calibrate-once"
            / m
            / "db"
        )
        folder = d / job["stream"] / "100"
        folder.mkdir(parents=True)
        plan = dict(
            method=m,
            jobs=[job],
            calibration="c",
            model="m",
            judge="j",
            data="d",
            sources="s",
            images={},
            adapters={},
        )
        if m != "none":
            plan["baseline_sha256"] = sig
        f = d / "plan.json"
        f.write_text(json.dumps(plan))
        if m == "none":
            sig = sha256(f.read_bytes()).hexdigest()
        rec = dict(
            reward=0, position=2, index=job["target_id"], written=False, trace="missing.json"
        )
        (folder / "db-dba-001.json").write_text(
            json.dumps(
                dict(
                    job,
                    method=m,
                    environment="db",
                    record=rec,
                    source_ids=["dbbench-std/1"],
                    cost={},
                    reward=0,
                )
            )
        )
    (row,) = collect(tmp_path, {"dba": 1})
    assert not row["request_match"] and all(
        x["review"] == "FileNotFoundError" for x in row["runs"].values()
    )
    plan["jobs"][0]["mark"] = 20
    f.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Plan mismatch"):
        list(collect(tmp_path, {"dba": 1}))
