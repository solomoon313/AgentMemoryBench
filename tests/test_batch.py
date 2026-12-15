import csv
import json
import sys
from time import sleep
from contextlib import nullcontext
from functools import partial
from unittest.mock import patch
from unittest.mock import Mock

import pytest

from agentmemorybench import batch, runner
from agentmemorybench.environments.locomo import PUBLIC


@pytest.mark.skipif(not PUBLIC.exists(), reason="Run scripts/setup_judge.sh")
@pytest.mark.parametrize(
    "suite,streams,targets",
    [
        ("smoke", 2, 8),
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
    count = 0
    for slug in slugs:
        path = root / "plans" / slug / "manifest.json"
        events = json.loads(path.read_text(encoding="utf-8"))["events"]
        kinds = [e["kind"] for e in events]
        assert kinds.count("execution") == kinds.count("qa")
        count += len(kinds) - kinds.count("session")
    assert count == targets
    sys.argv.extend(["--model", "changed"])
    with pytest.raises(SystemExit):
        batch.main()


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
        directory.mkdir()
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

    monkeypatch.setattr(runner, "run_claude", answer)
    monkeypatch.setattr(runner, "run_episode", execute)
    monkeypatch.setattr(runner, "online_judge", lambda _: nullcontext(grade))
    assert batch.run_one(slug, root=tmp_path, url="local", model="test", retries=1) == (slug, True)
    run = tmp_path / "runs" / slug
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


def offline_worker(slug, memory, *, root, updates, judge_pause):
    # Spawned processes exercise real checkpoints and progress messages without a model.
    def answer(session, *, question, **kwargs):
        if slug == "inflight":
            judge_pause["answering"] = True
            for _ in range(500):
                if judge_pause.get("reason"):
                    break
                sleep(0.02)
        if slug == "broken" and question == "second":
            return dict(result="API Error: 503", is_error=True, exit_code=1)
        return dict(result="ok", is_error=False, exit_code=0)

    def grade(prediction, *, usage):
        if slug == "empty":
            for _ in range(500):
                if judge_pause.get("answering"):
                    raise runner.JudgePaused("Insufficient SiliconFlow judge balance")
                sleep(0.02)
            raise AssertionError("Peer never started answering")
        return dict(llm_score=1)

    with (
        patch.object(runner, "run_claude", answer),
        patch.object(runner, "online_judge", lambda _: nullcontext(grade)),
        patch.object(runner.time, "sleep", lambda _: None),
    ):
        return batch.run_one(
            slug,
            memory,
            root=root,
            model="test",
            url="local",
            retries=5,
            updates=updates,
            judge_pause=judge_pause,
        )


@pytest.mark.parametrize("first", ["broken", "empty"])
def test_parallel_failure_isolated_and_later_work_runs(tmp_path, capsys, first):
    second = "inflight" if first == "empty" else "healthy"
    jobs = [(slug, "none") for slug in (first, second, "queued")]
    for slug, _ in jobs:
        plan = tmp_path / "plans" / slug
        plan.mkdir(parents=True)
        events = [dict(kind="qa", qa_id=q, question=q) for q in ("first", "second", "third")]
        (plan / "manifest.json").write_text(
            json.dumps(dict(task="db", seed=1, history=6, events=events))
        )
        (plan / "questions.jsonl").write_text("")
    results = batch.run_parallel(partial(offline_worker, root=tmp_path), jobs, jobs=2, plain=True)
    output = capsys.readouterr().out
    if first == "empty":
        assert results == [("empty", False), ("inflight", False)]
        assert "1 not started" in output and "retry" not in output
        assert not (tmp_path / "runs/queued").exists()
        for slug in ("empty", "inflight"):
            saved = tmp_path / "runs" / slug / "checkpoints"
            assert (saved / "000000.answer.json").exists()
            assert not list(saved.glob("*.done.json"))
        return
    assert results == [("broken", False), ("healthy", True), ("queued", True)]
    assert "retry 5/5" in output and "--resume broken" in output
    assert "reward=" not in output
    interrupted = tmp_path / "runs/broken"
    assert not (interrupted / "cost.json").exists()
    assert len((interrupted / "events.jsonl").read_text().splitlines()) == 1
    for slug in ("healthy", "queued"):
        assert json.loads((tmp_path / "runs" / slug / "cost.json").read_text())["events"] == 3


def test_resume_selects_one_stream(tmp_path, monkeypatch):
    (tmp_path / "smoke").mkdir()
    names = ["db/seed-1/locomo-6", "os/seed-1/locomo-6"]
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
