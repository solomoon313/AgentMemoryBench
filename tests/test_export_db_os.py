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


def test_five_domains_and_replay(tmp_path, monkeypatch):
    from scripts import export_procedural as ep

    slug = "balanced-5/seed-1/locomo-2"
    for seed in (1, 2, 3):
        for h in (2, 6):
            run = tmp_path / f"online/fixed/b012/stage2/runs/balanced-5/seed-{seed}/locomo-{h}"
            run.mkdir(parents=True)
            (run / "manifest.json").write_text('{"memory":"none"}')
            (run / "events.jsonl").write_text(
                "\n".join(
                    json.dumps(
                        dict(
                            kind="execution",
                            task=name,
                            index=1,
                            position=i,
                            reward=0,
                            trace="missing.json",
                        )
                    )
                    for i, name in enumerate(ep.DOMAINS.values())
                )
            )
    root = tmp_path / "replay/fixed/memory-Qwen3.5-9B/stage2/awm"
    root.mkdir(parents=True)
    for name in ["summary.json", "cases.jsonl"]:
        (root / name).touch()
    c = dict(
        kind="execution",
        stream=slug,
        target_id="kg-std/1",
        source_position=4,
        online=dict(reward=0.7),
        replay=[dict(round=40, reward=1), dict(round=60, reward=0)],
    )
    monkeypatch.setattr(
        ep, "panel", lambda root: (None, [{"kind": "qa", "question": "private"}, c])
    )
    for sub in ["", "calibrate-once"]:
        d = tmp_path / "transfer/dev-1226/runs" / sub / "none/alfworld"
        job = dict(stream=slug, target_id="a", mark=100, sources=[1])
        folder = d / slug / "100"
        folder.mkdir(parents=True)
        (d / "plan.json").write_text(json.dumps(dict(data="test", jobs=[job])))
        (folder / "a.json").write_text(
            json.dumps(
                dict(
                    job,
                    method="none",
                    environment="alfworld",
                    record=dict(trace="x", reward=1),
                    cost={},
                    reward=1,
                    source_ids=["alfworld-std/1"],
                )
            )
        )
    out = tmp_path / "test.gz"
    export(tmp_path, out, True, tasks=ep.DOMAINS, replay=ep.replay)
    text = gzip.decompress(out.read_bytes()).decode()
    rows = list(map(json.loads, text.splitlines()))
    assert len(rows) == 34 and "private" not in text
    assert {r["env"] for r in rows} == set(ep.DOMAINS)
    assert [r["state"] for r in rows if r["batch"] == "replay"] == ["FS", "SF"]
    assert {r["batch"] for r in rows} == {"dev", "dev-multi", "replay", "stage2"}
