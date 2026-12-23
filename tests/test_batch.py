import csv
import json
import sys
from contextlib import nullcontext
from functools import partial
from multiprocessing import current_process
from time import sleep
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from agentmemorybench import batch, runner
from agentmemorybench.environments.locomo import PUBLIC
from agentmemorybench.execution import event as event_module


@pytest.mark.skipif(not PUBLIC.exists(), reason="Run scripts/setup_judge.sh")
@pytest.mark.parametrize(
    "suite,streams,targets",
    [
        ("smoke", 2, 8),
        ("stage1", 30, 5970),
        ("stage2", 30, 5130),
        ("controlled", 36, 7164),
        ("ms-all", 30, 5130),
    ],
)
def test_freeze_once(tmp_path, monkeypatch, suite, streams, targets):
    indices = Mock(side_effect=[list(range(n)) for n in (300, 144, 150, 109, 200)])
    monkeypatch.setattr(batch.Controller, "get_indices", indices)
    monkeypatch.setattr(batch, "judge_api_key", lambda: pytest.fail("unexpected key prompt"))
    monkeypatch.setattr(sys, "argv", ["batch", suite, "--output", str(tmp_path), "--plan-only"])
    batch.main()
    batch.main()
    assert indices.call_count == (2 if suite == "smoke" else 5)
    root = tmp_path / suite
    slugs = json.loads((root / "batch.json").read_text())["streams"]
    assert len(slugs) == len(set(slugs)) == streams
    if suite == "stage1":
        assert {s.split("/")[0] for s in slugs} == set(batch.DOMAINS)
    if suite == "stage2":
        assert all(s.startswith("balanced-5/") for s in slugs)
    count = 0
    for slug in slugs:
        path = root / "plans" / slug / "manifest.json"
        events = json.loads(path.read_text(encoding="utf-8"))["events"]
        kinds = [e["kind"] for e in events]
        assert kinds.count("execution") == kinds.count("qa")
        if suite == "stage2":
            ids = [e["task"] for e in events if e["kind"] == "execution"]
            sizes = [ids.count(batch.TASKS[d]) for d in batch.DOMAINS]
            assert max(sizes) - min(sizes) <= 1
        count += len(kinds) - kinds.count("session")
    assert count == targets
    sys.argv.extend(["--model", "changed"])
    with pytest.raises(SystemExit):
        batch.main()


@pytest.mark.skipif(not PUBLIC.exists(), reason="Run scripts/setup_judge.sh")
@pytest.mark.parametrize("memory", ["none", "recent-context"])
def test_single_from_stage1(tmp_path, monkeypatch, memory):
    indices = Mock(side_effect=[list(range(n)) for n in (300, 144, 150, 109, 200)])
    monkeypatch.setattr(batch.Controller, "get_indices", indices)
    args = ["--output", str(tmp_path), "--plan-only"]
    monkeypatch.setattr(sys, "argv", ["batch", "stage1", *args])
    batch.main()
    source = tmp_path / "stage1"
    original = (source / "batch.json").read_bytes()
    sys.argv = ["batch", "single", *args, "--plans-from", str(source), "--memory", memory]
    batch.main()
    batch.main()
    assert indices.call_count == 5 and (source / "batch.json").read_bytes() == original
    root = tmp_path / "single"
    streams = json.loads((root / "batch.json").read_bytes())["streams"]
    assert len(set(streams)) == len(streams) == 36
    from collections import Counter

    counts = Counter(
        e["kind"]
        for name in streams
        for e in json.loads((root / "plans" / name / "manifest.json").read_bytes())["events"]
    )
    assert counts == Counter(session=189, qa=597, execution=2985)
    for slug in json.loads(original)["streams"]:
        src = source / "plans" / slug
        events = json.loads((src / "manifest.json").read_bytes())["events"]
        for dialogue in (False, True):
            name = "locomo/" + slug.split("/", 1)[1] if dialogue else slug
            assert name in streams
            dst = root / "plans" / name
            plan = json.loads((dst / "manifest.json").read_bytes())
            positions = [i for i, e in enumerate(events) if (e["kind"] != "execution") == dialogue]
            assert plan["source_positions"] == positions
            assert plan["events"] == [events[i] for i in positions]
            assert (dst / "questions.jsonl").read_bytes() == (
                (src / "questions.jsonl").read_bytes() if dialogue else b""
            )
    (src / "questions.jsonl").write_bytes(b"mismatch")
    with pytest.raises(ValueError, match="differs across domains"):
        batch.freeze_single(tmp_path / "bad", source, json.loads(original)["streams"], [1, 2, 3])


def test_single_report_missing_kind(tmp_path):
    for kind in ("execution", "qa"):
        path = tmp_path / "runs" / kind
        path.mkdir(parents=True)
        cost = dict(
            by_kind={kind: dict(count=2)},
            qa_correct=int(kind == "qa"),
            execution_successes=int(kind == "execution"),
            wall_elapsed_s=1,
            total=dict(actual_writes=0, action_count=0, update_excl_snapshot_s=0),
        )
        (path / "cost.json").write_text(json.dumps(cost))
    batch.report(tmp_path, ["execution", "qa"])
    with (tmp_path / "summary.csv").open() as f:
        execution, qa = csv.DictReader(f)
    assert execution["qa_accuracy"] == qa["success_rate"] == ""
    assert execution["success_rate"] == qa["qa_accuracy"] == "0.5"


def test_retry_pending_grading_and_rebuild_logs(tmp_path, monkeypatch):
    slug = "db/seed-1/locomo-6"
    plan = tmp_path / "plans" / slug
    plan.mkdir(parents=True)
    events = [
        dict(kind="session", session=1, text="conversation"),
        dict(kind="qa", qa_id="a", question="first"),
        dict(kind="execution", task="dbbench-std", index=3),
        dict(kind="qa", qa_id="b", question="second"),
    ]
    manifest = plan / "manifest.json"
    manifest.write_text(json.dumps(dict(task="db", seed=1, history=6, events=events)))
    questions = plan / "questions.jsonl"
    questions.write_text("references")
    calls = []
    cli = dict(
        result="candidate",
        is_error=False,
        exit_code=0,
        usage=dict(
            input_tokens=5,
            output_tokens=2,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )

    def answer(session, *, question, **kwargs):
        calls.append(question)
        return cli

    def execute(controller, index, directory, **kwargs):
        calls.append(index)
        kwargs["memory"]("request")
        directory.mkdir(exist_ok=True)
        path = directory / "trace.json"
        initial = dict(messages=[dict(role="user", content="request")])
        path.write_text(json.dumps(dict(initial=initial, turns=[], reward=0, cli=cli)))
        return path

    def grade(prediction, *, usage):
        key = prediction["qa_id"]
        calls.append(key)
        if key == "b" and calls.count("b") == 1:
            raise RuntimeError("interrupted")
        usage["judge_calls"] = 1
        return dict(qa_id=key, llm_score=int(key == "b"))

    monkeypatch.setattr(event_module, "run_claude", answer)
    monkeypatch.setattr(event_module, "run_episode", execute)
    monkeypatch.setattr(runner, "online_judge", lambda _, **kwargs: nullcontext(grade))
    assert batch.run_one(slug, root=tmp_path, url="local", model="test", retries=1) == (slug, True)
    run = tmp_path / "runs" / slug
    assert "interrupted" in next(run.glob("run-*.log")).read_text(encoding="utf-8")
    args = dict(model="test", memory="none", judge=True, resume_dir=run)
    assert runner.run_stream(manifest, tmp_path, None, **args) == run
    assert calls == ["first", "a", 3, "second", "b", "b"]
    rows = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    assert [r["position"] for r in rows] == [0, 1, 2, 3]
    assert [r["reward"] for r in rows[1:]] == [0, 0, 1]
    for name in ("scored", "predictions"):
        lines = (run / f"{name}.jsonl").read_text().splitlines()
        assert [json.loads(line)["qa_id"] for line in lines] == ["a", "b"]
    total = json.loads((run / "cost.json").read_text())["total"]
    assert total["agent_tokens"] == 21 and total["judge_calls"] == 2
    assert total["update_calls"] == 4 and total["search_calls"] == 3
    batch.report(tmp_path, ["unfinished", slug])
    with (tmp_path / "summary.csv").open() as file:
        missing, done = csv.DictReader(file)
    assert missing["status"] == "incomplete" and missing["qa_accuracy"] == ""
    assert done["qa_accuracy"] == "0.5" and done["success_rate"] == "0.0"
    questions.write_text("changed")
    with pytest.raises(ValueError, match="Different plan"):
        runner.run_stream(manifest, tmp_path, None, **args)


def offline_worker(slug, memory, *, root, updates, global_pause, judge_slots, memory_slots):
    # Spawned processes exercise real checkpoints and progress messages without a model.
    def answer(session, *, question, **kwargs):
        if slug == "inflight":
            (root / "answering").touch()
            assert global_pause.wait(15)
        return dict(result="ok", is_error=False, exit_code=0)

    def grade(prediction, *, usage):
        if slug in ("empty", "broken"):
            for _ in range(500):
                if (root / "answering").exists():
                    if slug == "broken":
                        raise RuntimeError("BadRequestError: Error code: 400")
                    raise batch.siliconflow.AccountPaused("Insufficient SiliconFlow judge balance")
                sleep(0.02)
            raise AssertionError("Peer never started answering")
        return dict(llm_score=1)

    with (
        patch.object(event_module, "run_claude", answer),
        patch.object(runner, "online_judge", lambda _, **kwargs: nullcontext(grade)),
        patch.object(runner.time, "sleep", lambda _: None),
    ):
        return batch.run_one(
            slug,
            memory,
            root=root,
            model="test",
            url="local",
            retries=1,
            updates=updates,
            global_pause=global_pause,
            judge_slots=judge_slots,
            memory_slots=memory_slots,
        )


@pytest.mark.parametrize("first", ["broken", "empty", "normal"])
def test_parallel_global_pause_and_queue(tmp_path, capsys, first, monkeypatch):
    second = "healthy" if first == "normal" else "inflight"
    jobs = [(slug, "none") for slug in (first, second, "queued")]
    for slug, _ in jobs:
        plan = tmp_path / "plans" / slug
        plan.mkdir(parents=True)
        events = [dict(kind="qa", qa_id=q, question=q) for q in ("first", "second", "third")]
        (plan / "manifest.json").write_text(
            json.dumps(dict(task="db", seed=1, history=6, events=events))
        )
        (plan / "questions.jsonl").write_text("")
    args = SimpleNamespace(
        memory=["none"],
        suite="smoke",
        seeds=[1],
        model="local",
        jobs=2,
        judge_jobs=2,
        retries=1,
        resume=None,
    )
    monkeypatch.setattr("agentmemorybench.status.hardware", lambda: [])
    monitor = batch.Monitor(tmp_path, {job[0]: job for job in jobs}, args)
    results = batch.run_parallel(
        partial(offline_worker, root=tmp_path), jobs, jobs=2, plain=True, monitor=monitor
    )
    output = capsys.readouterr().out
    if first != "normal":
        assert "PAUSING" in monitor.path.read_text(encoding="utf-8")
        assert results == [(first, False), ("inflight", False)]
        assert "0/3 complete, 2 paused, 1 not started" in output
        assert "GLOBAL PAUSE" in output
        if first == "empty":
            assert "retry" not in output
        else:
            assert "400" in output and "retry 1/1" in output
        assert not (tmp_path / "runs/queued").exists()
        for slug in (first, "inflight"):
            saved = tmp_path / "runs" / slug / "checkpoints"
            assert (saved / "000000.answer.json").exists()
            assert not list(saved.glob("*.done.json"))
        return
    assert results == [("normal", True), ("healthy", True), ("queued", True)]
    monitor.write("COMPLETED")
    assert "9/9 (100.0%)" in monitor.path.read_text(encoding="utf-8")
    restored = batch.Monitor(tmp_path, {job[0]: job for job in jobs}, args)
    for name, live in monitor.stats.items():
        assert restored.stats[name] == pytest.approx(dict(live), abs=1e-6)
    assert "reward=" not in output
    for slug in ("healthy", "queued"):
        assert json.loads((tmp_path / "runs" / slug / "cost.json").read_text())["events"] == 3


def test_pause_interrupts_retry_wait(tmp_path, monkeypatch):
    plan = tmp_path / "manifest.json"
    events = [dict(kind="qa", qa_id="a", question="first")]
    plan.write_text(json.dumps(dict(task="db", seed=1, history=6, events=events)))
    pause = Mock()
    pause.is_set.return_value = False
    pause.wait.return_value = True
    answer = Mock(side_effect=RuntimeError("vLLM offline"))
    monkeypatch.setattr(event_module, "run_claude", answer)
    with pytest.raises(runner.StreamPaused):
        runner.run_stream(
            plan, tmp_path, None, model="test", memory="none", retries=5, global_pause=pause
        )
    pause.wait.assert_called_once_with(1)
    assert answer.call_count == 1


def test_resume_selects_one_stream(tmp_path, monkeypatch):
    (tmp_path / "smoke").mkdir()
    names = ["db/seed-1/locomo-6", "os/seed-1/locomo-6"]
    for name in names:
        plan = tmp_path / "smoke" / "plans" / name
        plan.mkdir(parents=True)
        (plan / "manifest.json").write_text('{"events":[]}')
    monkeypatch.setattr(batch, "freeze", lambda *args: names)
    args = ["batch", "smoke", "--output", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*args, "--plan-only"])
    batch.main()
    monkeypatch.setattr(sys, "argv", [*args, "--resume", names[1]])
    monkeypatch.setattr(batch, "judge_api_key", lambda: "test")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test")
    run = Mock(return_value=[(names[1], True)])
    monkeypatch.setattr(batch, "run_parallel", run)
    batch.main()
    assert run.call_args.args[1] == [(names[1], "none")]
    assert run.call_args.args[0].keywords["retries"] == 5
    assert run.call_args.kwargs["judge_jobs"] == 2


def report_worker(slug, memory, *, updates, **kwargs):
    updates.put((slug, 1, 1, "Saved", "complete", None, None, None))
    return current_process().name


@pytest.mark.parametrize("method, expected_workers", [("everos", 2), ("none", 1)])
def test_stream_worker_lifetime(method, expected_workers):
    pending = [("db", method), ("os", method)]
    workers = batch.run_parallel(report_worker, pending, jobs=1, plain=True)
    assert len(set(workers)) == expected_workers


def check_limits(slug, memory, *, updates, judge_slots, memory_slots, global_pause):
    with judge_slots:
        assert not judge_slots.acquire(False)
        assert memory_slots.acquire(False)
        assert memory_slots.acquire(False)
        assert not memory_slots.acquire(False)
        memory_slots.release()
        memory_slots.release()
    updates.put((slug, 1, 1, "Saved", "complete", None, None, None))
    return slug, True


def test_independent_memory_limit():
    assert batch.run_parallel(
        check_limits, [("probe", "mem0")], jobs=1, plain=True, judge_jobs=1, memory_jobs=2
    ) == [("probe", True)]


@pytest.mark.parametrize(
    ("method", "role"),
    [
        ("mem0", "Mem0"),
        ("everos", "EverOS"),
        ("awm", "AWM"),
        ("ace", "ACE"),
        ("reme", "ReMe"),
        ("xskill", "XSkill"),
    ],
)
def test_memory_keys_prompt_once_per_pending_batch(tmp_path, monkeypatch, method, role):
    from agentmemorybench.evaluation import locomo

    monkeypatch.setattr(locomo, "SRC", tmp_path)
    (tmp_path / "evaluate.py").touch()
    monkeypatch.setenv("SILICONFLOW_API_KEY", "")
    monkeypatch.setenv(batch.siliconflow.key_name(role), "")
    monkeypatch.setattr("agentmemorybench.status.hardware", lambda: [])
    prompts = []
    monkeypatch.setattr(
        batch.siliconflow,
        "getpass",
        lambda text: prompts.append(text.split()[0]) or text.split()[0] + "-secret",
    )
    slug = "db/seed-1/locomo-6"
    folder = tmp_path / "smoke" / "plans" / slug
    folder.mkdir(parents=True)
    plan = folder / "manifest.json"
    plan.write_text('{"events":[]}')
    monkeypatch.setattr(batch, "freeze", lambda *args: [slug])
    run = Mock(return_value=[])
    monkeypatch.setattr(batch, "run_parallel", run)
    args = [
        "batch",
        "smoke",
        "--output",
        str(tmp_path),
        "--tokenizer",
        str(plan),
        "--memory",
        "none",
        method,
    ]
    monkeypatch.setattr(sys, "argv", args)
    batch.main()
    assert prompts == ["Judge", role]
    assert run.call_args.kwargs["memory_jobs"] == 2
    assert locomo.judge_api_key() == "Judge-secret"
    assert batch.siliconflow.api_key(role) == role + "-secret"
    monkeypatch.delenv(batch.siliconflow.key_name(role))
    monkeypatch.setattr(sys, "argv", [*args, "--resume", slug])
    batch.main()
    assert prompts == ["Judge", role]
    monkeypatch.setattr(sys, "argv", [*args, "--resume", method + "/" + slug, "--memory-jobs", "1"])
    batch.main()
    assert run.call_args.kwargs["memory_jobs"] == 1
    assert "memory LLM slots 1" in (tmp_path / "smoke/status.md").read_text(encoding="utf-8")
    assert prompts == ["Judge", role, role]
    for path in (tmp_path / "smoke").rglob("*"):
        if path.is_file():
            assert b"-secret" not in path.read_bytes()


@pytest.mark.skipif(not PUBLIC.exists(), reason="LoCoMo data not installed")
def test_single_workspace_clock(tmp_path, monkeypatch):
    from agentmemorybench.memories.timeline import timeline
    from agentmemorybench.memories.reme.memory import ReMe
    from agentmemorybench import siliconflow

    monkeypatch.setenv(siliconflow.key_name("ReMe"), "stub")
    monkeypatch.setattr(ReMe, "_open", lambda self, n: None)
    monkeypatch.setattr(
        batch.Controller,
        "get_indices",
        Mock(side_effect=[list(range(n)) for n in (300, 144, 150, 109, 200)]),
    )
    args = ["--output", str(tmp_path), "--plan-only"]
    monkeypatch.setattr(sys, "argv", ["batch", "stage1", *args])
    batch.main()
    src = tmp_path / "stage1"
    sys.argv = ["batch", "single", "--memory", "everos", "reme", "--plans-from", str(src), *args]
    batch.main()
    conv = {
        x["conversation_idx"]: x
        for x in map(json.loads, (PUBLIC / "conversations.jsonl").read_bytes().splitlines())
    }
    count = 0
    for slug in json.loads((src / "batch.json").read_bytes())["streams"]:
        old = json.loads((src / "plans" / slug / "manifest.json").read_bytes())
        new = json.loads((tmp_path / "single/plans" / slug / "manifest.json").read_bytes())
        events = new["events"]
        user = conv[new["history"]]
        mixed = timeline(user, old["events"])
        assert timeline(user, events) == [mixed[i] for i in new["source_positions"]]
        ends = set()
        for idx, (p, e) in enumerate(zip(new["source_positions"], events, strict=True)):
            assert e["kind"] == "execution"
            assert set(e) == {"kind", "task", "index", "source_session", "source_offset"}
            assert e["index"] == old["events"][p]["index"]
            if idx == len(events) - 1 or any(
                x["kind"] == "session"
                for x in old["events"][p + 1 : new["source_positions"][idx + 1]]
            ):
                ends.add(idx)
        bank = ReMe(tmp_path, 0, None, user, events)
        assert bank.boundaries == ends
        bank.loop.close()
        count += len(events)
    assert count == 2985
