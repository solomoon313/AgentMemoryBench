"""A small file-backed archived case, with synthetic text and a stand-in tokenizer."""

import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from . import source
from .test_intervention import save


def test_archive_and_fragment(tmp_path, monkeypatch):
    from scripts.replay import Snapshots, digest

    method = "mem0"
    stream = "balanced-5/seed-1/locomo-2"
    src = tmp_path / "online/runs" / method
    run = src / stream
    replay = tmp_path / "memory-Qwen3.5-9B/stage2" / method
    folder = replay / stream
    questions = tmp_path / "online/plans" / stream / "questions.jsonl"
    target = "conv-41#q0066"
    event = dict(kind="qa", qa_id=target, question="task")
    save(questions, dict(event, answer="synthetic test placeholder"))
    cfg = dict(
        memory=method,
        seed=1,
        history=2,
        task="balanced-5",
        model="model",
        judge_model="judge",
        events=[event] * 5,
        references_sha256=digest(questions),
        retrieval=dict(memory_tokens=30000, tokenizer_sha256="digest"),
        executable="claude",
        effort="low",
        timeout=10,
    )
    save(run / "manifest.json", cfg)
    save(run / "checkpoints/000001.done.json", dict(record=dict(event, position=1, reward=1)))
    series = Snapshots(run)
    archived = run / "snapshots/040/state.zip"
    archived.parent.mkdir(parents=True)
    with ZipFile(archived, "w") as archive:
        archive.writestr("completed", "2")
    series.data["points"]["040"] = dict(
        targets=2, completed=2, source="snapshots/040/state.zip", sha256=digest(archived)
    )
    save(series.path, series.data)
    save(folder / "plan.json", dict(snapshots=series.data, targets=[[40, 1, "qa"]]))
    save(replay / "summary.json", dict(mode="replay", panel="full", source_runs=str(src)))
    b = dict(round=40, snapshot=40, result="040/000001.json", trace="040/t.json", reward=0)
    save(
        replay / "cases.jsonl",
        dict(
            stream=stream,
            source_position=1,
            method=method,
            target_id=target,
            segment=40,
            online=dict(reward=1, checkpoint="checkpoints/000001.done.json"),
            replay=[b],
            history=2,
            seed=1,
        ),
    )
    text = "The archive at the market " * 6
    monkeypatch.setattr(source, "FACT", source.digest_text(text.strip()))
    units = ["first\n\nsecond", "[Conversation date: 2020-01-01]\n" + text, "third"]
    payload = "\n\n".join(units)
    rec = dict(
        event,
        position=1,
        cli=dict(result="mock"),
        reward=0,
        trace="t.json",
        injected_chars=len(payload),
        injected_tokens=len(payload),
        injected_items=3,
    )
    save(
        folder / b["result"],
        dict(
            source_position=1,
            snapshot=40,
            score=dict(llm_score=0),
            record=rec,
            candidates=[dict(content=u, source_positions=[0], chunk=None) for u in units],
        ),
    )
    t = dict(
        event,
        capture="messages-v1",
        cli=dict(result="mock"),
        turns=[dict(action={})],
        initial=dict(
            messages=[
                dict(
                    content=[dict(type="text", text=source.PREFIX + payload + source.SEP + "task")]
                )
            ]
        ),
    )
    save(folder / b["trace"], t)
    runtime = dict(
        encoder=SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=s)),
        tokenizer_sha256="digest",
        model="model",
        judge=dict(model="judge"),
    )
    meta = dict(
        method=method,
        stream=stream,
        position=1,
        before="First",
        after="M40",
        target=target,
        rewards=[1, 0],
        traces=["a.json", "t.json"],
    )
    key = source.digest_text(json.dumps(meta, sort_keys=True))[:16]
    monkeypatch.setattr(source, "MARIA", key)
    panel = tmp_path / "panel.jsonl"
    fragment = dict(id="B3", kind="memory", offset=payload.index(units[1]), text=units[1])
    save(panel, dict(id=key, meta=meta, case=dict(B=dict(events=[fragment]))))
    case = source.freeze(tmp_path, panel, key, len, runtime)
    assert case["edit"]["rank"] == 2
    assert case["arms"]["removal"]["text"] == "first\n\nsecond\n\nthird"
    assert case["arms"]["original"]["text"] == payload
    save(folder / b["trace"], dict(t, cli=dict(result="changed")))
    with pytest.raises(ValueError, match="prediction"):
        source.freeze(tmp_path, panel, key, len, runtime)
    save(folder / b["trace"], t)
    archived.write_bytes(b"changed")
    with pytest.raises(ValueError, match="snapshot"):
        source.freeze(tmp_path, panel, key, len, runtime)
