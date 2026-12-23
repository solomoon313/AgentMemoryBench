"""Time boundaries, isolated read views and recovery without model calls."""

import json
import shutil
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from agentmemorybench import runner
from agentmemorybench.execution import event
from agentmemorybench.memories.base import MemoryQuery, MemoryUsage
from agentmemorybench.memories.retrieval import RetrievalMemory
from agentmemorybench.memories.runtime import StreamContext
from agentmemorybench.snapshots import Snapshots, boundaries, slot, snapshot_view
from scripts.snapshots import process


def test_boundaries():
    qa = dict(kind="qa")
    session = dict(kind="session")
    assert boundaries([session, qa, session, qa, qa, qa, qa, qa, session]) == {
        "020": (2, 4),
        "040": (3, 5),
        "060": (4, 6),
        "080": (5, 7),
        "100": (6, 9),
    }
    assert boundaries([session]) == {}
    assert boundaries([qa] * 204)["020"] == (41, 41)


def context(run):
    return StreamContext(run, [], None, "local", None, {}, run, 16384)


@pytest.mark.parametrize("memory", ["none", "streamicl", "chunk-rag", "recent-context"])
def test_capture_resume_backfill(tmp_path, monkeypatch, memory):
    from tokenizers import Tokenizer, models

    path = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"unknown": 0}, unk_token="unknown")).save(str(path))
    monkeypatch.setattr(RetrievalMemory, "embed", lambda self, texts, usage: [[1.0] for _ in texts])
    events = [dict(kind="session", session=0, text="first")]
    for i in range(5):
        events.append(dict(kind="qa", qa_id=str(i), question=f"question {i}"))
        events.append(dict(kind="session", session=i + 1, text=f"session {i + 1}"))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(dict(task="balanced-5", history=2, seed=1, events=events)))
    answer = Mock(return_value=dict(exit_code=0, is_error=False, result="response"))
    monkeypatch.setattr(event, "run_claude", answer)
    run = tmp_path / "run"
    options = dict(memory=memory, model="test", resume_dir=run, tokenizer=path)
    with monkeypatch.context() as patch:
        patch.setattr(Snapshots, "record", Mock(side_effect=[None, RuntimeError("interrupted")]))
        with pytest.raises(RuntimeError, match="interrupted"):
            runner.run_stream(plan, tmp_path, None, **options)
    runner.run_stream(plan, tmp_path, None, **options)
    assert answer.call_count == 5
    assert process(run, False) == 5
    manifest = run / "snapshots/manifest.json"
    original = manifest.read_bytes()
    points = json.loads(original)["points"]
    assert points["020"]["completed"] == 2 and points["100"]["completed"] == 11
    if memory != "none":
        with snapshot_view(context(run), 20) as search:
            hits = search(MemoryQuery(99, "locomo", "first"), usage=MemoryUsage())
            assert hits and all(max(h.source_positions) < 2 for h in hits)
        with snapshot_view(context(run), 100) as search:
            hits = search(MemoryQuery(1, "locomo", "first"), usage=MemoryUsage())
            assert any(max(h.source_positions) > 1 for h in hits)
    shutil.rmtree(run / "snapshots")
    assert process(run, True) == 5 and manifest.read_bytes() == original
    assert answer.call_count == 5
    if memory != "none":
        p = run / "checkpoints/000000.done.json"
        state = json.loads(p.read_bytes())
        state["entries"][0]["content"] = "tampered"
        p.write_text(json.dumps(state))
        with pytest.raises(ValueError, match="inconsistent snapshot"):
            process(run, False)


@pytest.mark.parametrize("memory", ["mem0", "everos", "reme", "xskill"])
def test_archived_slots(tmp_path, memory, monkeypatch):
    spec = dict(
        memory=memory,
        task="db",
        seed=1,
        history=2,
        model="test",
        events=[dict(kind="execution")] * 5,
    )
    (tmp_path / "manifest.json").write_text(json.dumps(spec))
    series = Snapshots(tmp_path)
    for i in range(5):
        path = tmp_path / slot(memory, i + 1)
        path.parent.mkdir(exist_ok=True)
        with ZipFile(path, "w") as z:
            z.writestr("completed", str(i + 1))
            z.writestr("main.json", '["example"]')
            z.writestr("skills/example/SKILL.md", f"version {i + 1}")
        series.record(dict(record=dict(position=i)))
    with ZipFile(tmp_path / "snapshots/020/state.zip") as z:
        assert z.read("completed") == b"1"
    if memory == "xskill":
        monkeypatch.setenv("XSKILL_VLLM_API_KEY", "stub")
        with snapshot_view(context(tmp_path), 20) as skills:
            assert (skills / "example/SKILL.md").read_text() == "version 1"
            (skills / "example/SKILL.md").write_text("changed")
        with snapshot_view(context(tmp_path), 20) as skills:
            assert (skills / "example/SKILL.md").read_text() == "version 1"
    (tmp_path / "snapshots/manifest.json").unlink()
    with pytest.raises(ValueError, match="overwritten"):
        Snapshots(tmp_path).record(dict(record=dict(position=0)))
