import json
import gzip
from scripts.export_db_os import export, episode


def test_offline_export(tmp_path):
    for seed in (1, 2, 3):
        for h in (2, 6):
            folder = tmp_path / f"online/fixed/b012/stage2/runs/balanced-5/seed-{seed}/locomo-{h}"
            folder.mkdir(parents=True)
            (folder / "manifest.json").write_text('{"memory":"none"}')
            rec = dict(
                kind="execution", task="os-std", index=1, position=8, reward=1, trace="t.json"
            )
            (folder / "events.jsonl").write_text(
                json.dumps(dict(kind="qa", question="private")) + "\n" + json.dumps(rec)
            )
            turn = dict(
                action=dict(
                    tool_calls=[
                        dict(
                            id="c",
                            function=dict(name="bash_action", arguments="token password=example"),
                        )
                    ]
                ),
                response=dict(
                    finish=False,
                    messages=[
                        dict(role="tool", content="public", tool_call_id="c"),
                        dict(role="tool", content="private", tool_call_id="other"),
                    ],
                ),
            )
            t = dict(
                reward=1,
                initial=dict(messages=[dict(content="test")]),
                turns=[turn],
                cli=dict(result="private"),
            )
            (folder / "t.json").write_text(json.dumps(t))
            assert episode(folder, rec)["request"] == "test"
            if h == 6:
                t.update(
                    worker=dict(request="worker", turns=[turn]), turns=[dict(reasoning="private")]
                )
                (folder / "t.json").write_text(json.dumps(t))
    base = tmp_path / "transfer/e9-os-v2/runs/streamicl/os"
    job = dict(stream="balanced-5/seed-1/locomo-2", mark=20, target_id="os-0001", sources=[8])
    p = base / job["stream"] / "020"
    p.mkdir(parents=True)
    (base / "plan.json").write_text(json.dumps(dict(jobs=[job], data="digest")))
    (p / "os-0001.json").write_text(
        json.dumps(
            dict(
                job,
                method="streamicl",
                environment="os",
                source_ids=["os-std/1"],
                reward=0,
                record=dict(reward=0, read_positions=[8]),
                cost={},
                candidates=["private"],
            )
        )
    )
    out = tmp_path / "out.gz"
    export(tmp_path, out)
    text = gzip.decompress(out.read_bytes()).decode()
    rows = list(map(json.loads, text.splitlines()))
    assert len(rows) == 7 and rows[-1]["read_positions"] == [8]
    assert "private" not in text and "example" not in text and "public" in text
    assert rows[1]["request"] == "worker"

    for method, root in [
        ("awm", "memory-Qwen3.5-9B/awm"),
        ("xskill", "memory-Qwen3.5-9B/xskill-v12"),
        ("streamicl", "b012"),
        ("recent-context", "baselines/recent-context"),
    ]:
        run = tmp_path / "online/fixed" / root / "stage2/runs" / method / job["stream"]
        run.mkdir(parents=True)
        (run / "manifest.json").write_text(json.dumps(dict(memory=method)))
        (run / "events.jsonl").write_text(
            json.dumps(dict(rec, read_positions=[5], injected_tokens=13, content="private"))
        )
    extended = tmp_path / "all.gz"
    export(tmp_path, extended, all_methods=True)
    text = gzip.decompress(extended.read_bytes()).decode()
    assert "private" not in text
    extra = [
        r
        for r in map(json.loads, text.splitlines())
        if r["batch"] == "stage2" and r["method"] != "none"
    ]
    assert {r["method"] for r in extra} == {"awm", "xskill", "streamicl", "recent-context"}
    assert all(r["read_positions"] == [5] and "steps" not in r for r in extra)
