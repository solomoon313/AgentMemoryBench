"""Replay tests use the real checkpoint, snapshot, Event and scoring paths with fake providers."""

import json
import sys
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from agentmemorybench.execution import event
from agentmemorybench.memories.no_memory.memory import NoMemory
from agentmemorybench.snapshots import Snapshots, digest
from scripts import replay


def test_three_metrics_and_seed_variance():
    targets = [(j, j + k, kind) for j in replay.MARKS for k, kind in enumerate(("qa", "execution"))]
    scores = {
        (i, p): int(p == 20 and i == 60 or p == 21 and i == 20)
        for i in replay.MARKS
        for j, p, _ in targets
        if j <= i
    }
    r = replay.metrics(scores, targets)
    assert r["qa"]["replay_sr"] == 0 and r["qa"]["bwt"] == 0
    assert r["qa"]["forgetting"] == 0.25
    assert r["qa"]["bwt_by_gap"] == {1: 0, 2: 1 / 3, 3: 0, 4: 0}
    assert r["execution"]["bwt"] == -0.25
    assert sum(map(len, r["qa"]["matrix"].values())) == 15
    one = replay.metrics(dict.fromkeys(scores, 1), targets)
    assert one["qa"]["replay_sr"] == 1 and one["qa"]["forgetting"] == 0
    stats = replay.aggregate([(1, r), (1, one), (2, one), (2, one)])["qa"]["replay_sr"]
    assert stats["by_seed"] == {1: 0.5, 2: 1}
    assert stats["variance"] == 0.125 and stats["sd"] == pytest.approx(0.125**0.5)
    assert replay.aggregate([(1, r)])["qa"]["bwt"]["variance"] is None


def test_selection_is_paired():
    events = []
    for _ in range(5):
        events.extend(
            [dict(kind="session")]
            + [dict(kind="qa")] * 7
            + [dict(kind="execution", task=i % 5) for i in range(8)]
        )
    spec = dict(events=events, history=2, seed=3, task="balanced-5")
    selected = replay.sample(spec, 5)
    assert selected == replay.sample(dict(spec, memory="mem0"), 5)
    assert len(set(selected)) == 50
    for mark in replay.MARKS:
        assert (
            len({events[p]["task"] for j, p, k in selected if j == mark and k == "execution"}) == 5
        )
    with pytest.raises(ValueError):
        replay.sample(spec, 8)


def test_read_only_replay_resume(tmp_path, monkeypatch):
    source = tmp_path / "source"
    slug = "balanced-5/seed-1/locomo-6"
    run = source / "runs" / slug
    refs = source / "plans" / slug / "questions.jsonl"
    refs.parent.mkdir(parents=True)
    refs.write_text("")
    (run / "checkpoints").mkdir(parents=True)
    events = []
    for i in range(5):
        events.extend(
            [
                dict(kind="session", session=i, text="history"),
                dict(kind="qa", question="when?", qa_id=str(i)),
                dict(kind="execution", task="os-std", index=i),
            ]
        )
    spec = dict(
        task="balanced-5",
        seed=1,
        history=6,
        memory="none",
        model="test",
        events=events,
        judge=True,
        judge_model=replay.MODEL,
        effort="medium",
        timeout=1,
        executable="claude",
        references_sha256=digest(refs),
    )
    replay.save(source / "batch.json", dict(settings={"suite": "stage2"}, streams=[slug]))
    replay.save(run / "manifest.json", spec)
    replay.save(run / "cost.json", dict(events=len(events)))
    series = Snapshots(run)
    for i in range(len(events)):
        item = dict(record=dict(position=i, reward=0))
        replay.save(run / "checkpoints" / f"{i:06d}.done.json", item)
        series.record(item)
    frozen = {p: digest(p) for p in source.rglob("*") if p.is_file()}
    answer = Mock(return_value=dict(exit_code=0, is_error=False, result="response"))
    monkeypatch.setattr(event, "run_claude", answer)

    def episode(controller, index, directory, **kw):
        assert kw["memory"]("request") == ""
        directory.mkdir(exist_ok=True)
        path = directory / f"os-{index}.json"
        replay.save(
            path,
            dict(worker=dict(request="request", turns=[]), cli={}, reward=1, status="completed"),
        )
        return path

    execute = Mock(side_effect=episode)
    monkeypatch.setattr(event, "run_episode", execute)
    monkeypatch.setattr(NoMemory, "update", Mock(side_effect=AssertionError))
    monkeypatch.setattr(
        replay, "online_judge", lambda p: nullcontext(lambda *a, **kw: dict(llm_score=1))
    )
    out = tmp_path / "e8"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--source",
            str(source),
            "--output",
            str(out),
            "--memory",
            "none",
            "--model",
            "test",
            "--tokenizer",
            "unused",
            "--per-kind",
            "1",
            "--plan-only",
        ],
    )
    replay.main()
    assert not answer.called
    sys.argv.pop()
    replay.main()
    replay.main()
    assert execute.call_count == answer.call_count == 15
    root = out / "stage2/none"
    assert json.loads((root / "summary.json").read_bytes())["execution"]["replay_sr"]["mean"] == 1
    row = json.loads((root / slug / "020/000001.json").read_bytes())
    cases = [json.loads(line) for line in (root / "cases.jsonl").read_bytes().splitlines()]
    assert len(cases) == 10
    assert cases[0]["target_id"] == "0" and len(cases[0]["replay"]) == 5
    assert cases[1]["target_id"] == "os-std/0"
    assert (root / slug / cases[0]["replay"][-1]["trace"]).exists()
    assert (run / cases[0]["online"]["checkpoint"]).exists()
    original = (root / "summary.json").read_bytes()
    with monkeypatch.context() as m:
        m.setattr(replay, "online_judge", Mock(side_effect=AssertionError))
        m.setattr(replay, "Controller", Mock(side_effect=AssertionError))
        sys.argv.append("--report-only")
        replay.main()
        sys.argv.pop()
        assert (root / "summary.json").read_bytes() == original
    assert row["online"] == 0 and row["record"]["reward"] == 1
    assert not (root / slug / "020/000004.json").exists()
    assert frozen == {p: digest(p) for p in source.rglob("*") if p.is_file()}
    sys.argv[-2:] = ["--full", "--frozen-null"]
    observed = []
    original = replay.probe

    def check_cutoff(ctx, mark, pos, *args):
        observed.append((mark, pos))
        return original(ctx, mark, pos, *args)

    monkeypatch.setattr(replay, "probe", check_cutoff)
    replay.main()
    assert len(observed) == 30
    assert all(mark == 20 * (1 + p // 3) for mark, p in observed)
    frozen_row = json.loads(
        (out / "frozen-null/stage2/none" / slug / "100/000001.json").read_bytes()
    )
    assert frozen_row["snapshot"] == 20 and frozen_row["evaluation_round"] == 100
    assert frozen == {p: digest(p) for p in source.rglob("*") if p.is_file()}
    refs.write_text("changed")
    with pytest.raises(ValueError, match="references"):
        replay.main()


@pytest.mark.parametrize("memory", ["streamicl", "recent-context"])
def test_probe_logs_only_frozen_candidates(tmp_path, monkeypatch, memory):
    from agentmemorybench.memories.retrieval import RetrievalMemory
    from agentmemorybench.memories.runtime import StreamContext

    events = [dict(kind="qa", question="when?", qa_id=str(i)) for i in range(5)]
    spec = dict(
        task="balanced-5",
        seed=1,
        history=6,
        memory=memory,
        model="test",
        events=events,
        effort="medium",
        timeout=1,
        executable="claude",
    )
    (tmp_path / "checkpoints").mkdir()
    replay.save(tmp_path / "manifest.json", spec)
    series = Snapshots(tmp_path)
    for i in range(5):
        item = dict(
            record=dict(position=i),
            entries=[dict(position=i, content=f"entry {i}", vector=[1.0], chunk=None)],
        )
        replay.save(tmp_path / "checkpoints" / f"{i:06d}.done.json", item)
        series.record(item)
    monkeypatch.setattr(RetrievalMemory, "embed", lambda self, texts, usage: [[1.0]])
    answer = Mock(return_value=dict(exit_code=0, is_error=False, result="response"))
    monkeypatch.setattr(event, "run_claude", answer)
    from tokenizers import Tokenizer, models, pre_tokenizers

    encoder = Tokenizer(models.WordLevel({"?": 0}, unk_token="?"))
    encoder.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    budget = 3 if memory == "recent-context" else 16384
    ctx = StreamContext(tmp_path, [], encoder, "local", None, spec, tmp_path, budget)
    row = replay.probe(
        ctx, 40, 0, tmp_path / "results", None, lambda *a, **kw: dict(llm_score=1), 0
    )
    expected = "0\n\nentry 1" if memory == "recent-context" else "entry 0\n\nentry 1"
    assert answer.call_args.kwargs["memory"] == expected
    assert [e["content"] for e in row["candidates"]] == ["entry 0", "entry 1"]
    assert row["record"]["read_positions"] == [0, 1]


@pytest.mark.parametrize("n, expected", [(97, 584), (102, 614)])
def test_full_panel(n, expected):
    events = [dict(kind="session")]
    for i in range(n):
        events.extend([dict(kind="execution", task="db"), dict(kind="qa")])
    events.append(dict(kind="session"))
    panel = replay.sample(dict(task="balanced-5", seed=1, history=2, events=events), None)
    assert [p for _, p, _ in panel] == list(range(1, 2 * n + 1))
    scores = {(i, p): int(j == 20) for j, p, _ in panel for i in replay.MARKS if j <= i}
    assert len(scores) == expected
    for r in replay.metrics(scores, panel).values():
        assert r["replay_sr"] == r["segment_sizes"][20] / n
        assert r["forgetting"] == r["bwt"] == 0


def test_historical_b0_retest_matches_ids(monkeypatch, tmp_path):
    from scripts import audit_b0_retest as audit

    def records(run):
        old = "stage1" in run.parts
        return dict(model="same"), [
            dict(kind="session"),
            dict(kind="qa", position=1, qa_id="q", reward=int(old)),
            dict(kind="execution", position=2, task="os-std", index=22, reward=int(not old)),
        ]

    monkeypatch.setattr(audit, "records", records)
    assert audit.compare(tmp_path) == {("qa", 1, 0): 6, ("execution", 0, 1): 6}

    def mismatch(run):
        spec, rows = records(run)
        if "stage1" in run.parts:
            rows[-1]["index"] = 23
        return spec, rows

    monkeypatch.setattr(audit, "records", mismatch)
    with pytest.raises(ValueError, match="Unmatched"):
        audit.compare(tmp_path)


def test_paired_intervals_cluster_repeated_tasks():
    cases = [
        dict(
            kind="execution",
            task="os-std",
            seed=seed,
            stream=str(seed),
            target_id=x,
            online={"reward": 0},
            replay=[{"reward": 1}, {"reward": int(x == "X")}],
        )
        for seed in (1, 2, 3)
        for x in ("X", "Y")
    ]
    r = replay.paired_gains(cases, draws=200)
    assert r["execution"] == r["os-std"]
    v = r["execution"]
    assert (v["n"], v["unique_targets"]) == (6, 2)
    assert v["early_gain"]["ci95"] == [1, 1]
    assert v["overall_gain"]["delta"] == pytest.approx(0.5)
    assert v["later_gain"]["delta"] == pytest.approx(-0.5)
    assert replay.paired_gains(cases[:1])["execution"]["overall_gain"]["ci95"] is None
