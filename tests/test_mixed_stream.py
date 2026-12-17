import json
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

from agentmemorybench import runner
from agentmemorybench.environments.locomo import PUBLIC, History, load_histories
from agentmemorybench.execution import event as event_module
from agentmemorybench.memories import runtime
from agentmemorybench.memories.base import MemoryQuery
from agentmemorybench.scenarios import mixed_stream as ms


def test_public_data_boundary_and_causality(tmp_path, api, monkeypatch):
    sessions = [
        {
            "session_index": i,
            "date_time": f"day {i}",
            "messages": [
                {
                    "speaker": "Mira",
                    "text": f"message {i}",
                    "dia_id": f"D{i}:1",
                    "blip_caption": "forbidden-caption",
                }
            ],
        }
        for i in range(1, 4)
    ]
    (tmp_path / "conversations.jsonl").write_text(
        json.dumps({"conversation_idx": 0, "sessions": sessions})
    )
    questions = [
        dict(
            conversation_idx=0,
            qa_index=i,
            qa_id=str(i),
            question="What?",
            category="1",
            answer=["secret-gold"],
            evidence=ids,
            is_multi_modality=i == 3,
        )
        for i, ids in enumerate([["D2:1", "D1:1"], [], ["D4:1"], ["D1:1"]])
    ]
    (tmp_path / "questions.jsonl").write_text("\n".join(map(json.dumps, questions)))
    ctl, requests, replies = api
    replies.append((200, ["worker-key"], None))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "plan",
            "--task",
            "db",
            "--data",
            str(tmp_path),
            "--output",
            str(tmp_path),
            "--url",
            ctl.base_url,
        ],
    )
    ms.main()
    assert len(requests) == 1 and requests[0][1].startswith("/api/get_indices?")
    dest = tmp_path / "db/seed-1/locomo-0"
    text = (dest / "manifest.json").read_text()
    assert "secret-gold" not in text and "forbidden-caption" not in text
    plan = json.loads(text)
    assert plan["excluded"] == ["1", "2"]
    events = plan["events"]
    assert [events[i]["session"] for i in (0, 1, 4)] == [1, 2, 3]
    assert {r["kind"] for r in events[2:4]} == {"execution", "qa"}
    assert json.loads((dest / "questions.jsonl").read_text()) == {
        k: v for k, v in questions[0].items() if k not in {"is_multi_modality", "evidence"}
    }


@pytest.mark.skipif(not PUBLIC.exists(), reason="Run scripts/setup_judge.sh")
def test_refined_counts():
    histories = load_histories()
    assert [histories[i].count for i in range(10)] == [85, 58, 97, 104, 102, 50, 102, 99, 77, 81]
    assert sum(len(h.excluded) for h in histories.values()) == 6


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_quota_reuse_and_controlled_pairing(seed):
    histories = {
        i: History({1: "text"}, {1: [{"qa_id": str(j), "question": "?"} for j in range(n)]})
        for i, n in enumerate([85, 58, 97, 104, 102, 50, 102, 99, 77, 81])
    }
    pools = {d: list(range(n)) for d, n in zip(ms.DOMAINS, [300, 144, 150, 109, 200])}
    draws = ms.assignments(histories, pools, "ms-all", seed)
    assert draws == ms.assignments(
        histories, {d: ids[::-1] for d, ids in pools.items()}, "ms-all", seed
    )
    for user, slots in draws.items():
        assert len(set(slots)) == len(slots) == histories[user].count
        counts = Counter(d for d, _ in slots)
        assert max(counts.values()) - min(counts.values()) <= 1
    for domain, ids in pools.items():
        samples = [i for slots in draws.values() for d, i in slots if d == domain]
        assert len(samples) == 171 and len(set(samples)) == min(len(ids), 171)
    balanced = ms.assignments(histories, pools, "balanced-5", seed)
    for d, ids in pools.items():
        single = ms.assignments(histories, {d: ids}, d, seed)
        for user in [2, 6]:
            assert all(
                slot == single[user][j] for j, slot in enumerate(balanced[user]) if slot[0] == d
            )
            for pairs in (2, None):
                left, refs = ms.schedule(histories[user], single[user], user, seed, pairs)
                right, _ = ms.schedule(histories[user], balanced[user], user, seed, pairs)
                assert len(refs) == (pairs or histories[user].count)
                assert [e.get("qa_id") for e in left] == [e.get("qa_id") for e in right]


def test_unknown_memory_cannot_label_a_no_memory_run(tmp_path):
    with pytest.raises(ValueError, match="Unknown memory method"):
        runner.run_stream(tmp_path / "manifest.json", tmp_path, None, model="local", memory="typo")
    assert not list(tmp_path.iterdir())


def test_stream_boundaries(tmp_path, monkeypatch):
    bank = Mock(wraps=runtime.NoMemory())
    monkeypatch.setattr(runtime, "NoMemory", lambda: bank)
    events = [
        dict(kind="session", session=1, text="first-dialogue"),
        dict(kind="qa", qa_id="one", question="first-question"),
        dict(kind="execution", task="dbbench-std", index=0),
        dict(kind="qa", qa_id="two", question="second-question"),
        dict(kind="session", session=2, text="future-dialogue"),
        dict(kind="qa", qa_id="three", question="third-question"),
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(task="db", seed=1, history=0, events=events)))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "private")
    inputs = []

    def cli(command, *, input, cwd, env, **kwargs):
        assert not list(cwd.iterdir()) and "SILICONFLOW_API_KEY" not in env
        config = Path(command[command.index("--mcp-config") + 1])
        assert json.loads(config.read_text()) == {"mcpServers": {}}
        inputs.append(input)
        event = dict(type="result", subtype="success", is_error=False, result="private-prediction")
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(event))

    def execute(controller, index, directory, **kwargs):
        # The first QA must already have a durable score before we enter DB.
        first = json.loads((directory.parent / "scored.jsonl").read_text())
        assert first["qa_id"] == "one" and first["llm_score"] == 0
        previous = (directory.parent / "events.jsonl").read_text().splitlines()
        assert json.loads(previous[-1])["reward"] == 0
        inputs.append(kwargs["memory"]("Count rows"))
        directory.mkdir(exist_ok=True)
        path = directory / "db.json"
        initial = {"messages": [{"role": "user", "content": "Count rows"}]}
        action = {"role": "assistant", "content": "42"}
        terminal = {"finish": True, "messages": [{"role": "tool", "content": "secret-grade"}]}
        turns = [{"action": action, "response": terminal}]
        path.write_text(json.dumps({"initial": initial, "turns": turns, "reward": 1, "cli": {}}))
        return path

    @contextmanager
    def judge(questions, **kwargs):
        assert questions == tmp_path / "questions.jsonl"
        assert not inputs

        def grade(prediction, *, usage):
            qa_id = prediction["qa_id"]
            assert len(inputs) == {"one": 1, "two": 3, "three": 4}[qa_id]
            return dict(qa_id=qa_id, llm_score=int(qa_id != "one"), answer="secret-grade")

        yield grade

    monkeypatch.setattr(runner, "online_judge", judge)
    monkeypatch.setattr(subprocess, "run", cli)
    monkeypatch.setattr(event_module, "run_episode", execute)
    run = runner.run_stream(manifest, tmp_path, None, model="local", memory="none", judge=True)
    assert (run / "scored.jsonl").exists()
    assert inputs == ["first-question", "", "second-question", "third-question"]
    queries = [call.args[0] for call in bank.search.call_args_list]
    assert [q.position for q in queries] == [1, 2, 3, 5]
    assert queries[1] == MemoryQuery(2, "dbbench-std", "Count rows")
    updates = [call.args[0] for call in bank.update.call_args_list]
    assert [u.kind for u in updates] == [event["kind"] for event in events]
    assert [u.feedback for u in updates] == [None, 0, 1, 1, None, 1]
    assert [m["content"] for m in updates[1].messages] == ["first-question", "private-prediction"]
    assert [m["content"] for m in updates[2].messages] == ["Count rows", "42"]
    records = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    assert [row["reward"] for row in records if row["kind"] == "qa"] == [0, 1, 1]
    assert [row["kind"] for row in records] == [event["kind"] for event in events]
    assert all(row["read_positions"] == [] and not row["written"] for row in records)
    report = json.loads((run / "cost.json").read_text())
    totals = report["total"]
    assert (report["events"], report["targets"]) == (6, 4)
    assert (totals["search_calls"], totals["update_calls"], totals["actual_writes"]) == (4, 6, 0)
    assert (
        totals["memory_llm_tokens"] == totals["injected_tokens"] == totals["embedding_tokens"] == 0
    )
    assert totals["agent_tokens"] is None  # The fake CLI omits usage.
    assert report["by_kind"]["execution"]["total"]["action_count"] == 1
    assert report["by_kind"]["qa"]["total"]["agent_elapsed_s"] > 0
    assert totals["elapsed_excl_judge_s"] == pytest.approx(
        totals["elapsed_s"] - totals["judge_elapsed_s"]
    )
    assert len((run / "predictions.jsonl").read_text().splitlines()) == 3


@pytest.mark.parametrize("judge", [True, False])
def test_grading_failure_stops_stream_and_ungraded_mode_skips_judge(tmp_path, monkeypatch, judge):
    bank = Mock(wraps=runtime.NoMemory())
    monkeypatch.setattr(runtime, "NoMemory", lambda: bank)
    manifest = tmp_path / "manifest.json"
    events = [dict(kind="qa", qa_id=q, question=q) for q in ("one", "two")]
    manifest.write_text(json.dumps(dict(task="db", seed=1, history=0, events=events)))
    calls = []

    def answer(session, *, question, **kwargs):
        calls.append(question)
        return dict(result="candidate", is_error=False, exit_code=0)

    def grade(prediction, *, usage):
        raise RuntimeError("judge unavailable")

    monkeypatch.setattr(event_module, "run_claude", answer)
    monkeypatch.setattr(runner, "online_judge", lambda _, **kwargs: nullcontext(grade))
    if judge:
        with pytest.raises(RuntimeError, match="judge unavailable"):
            runner.run_stream(manifest, tmp_path, None, model="local", memory="none", judge=True)
        assert calls == ["one"]
        bank.update.assert_not_called()
        run = next(tmp_path.rglob("predictions.jsonl")).parent
        assert not (run / "cost.json").exists()
        assert json.loads((run / "predictions.jsonl").read_text())["qa_id"] == "one"
        assert not (run / "scored.jsonl").read_text()
    else:
        run = runner.run_stream(manifest, tmp_path, None, model="local", memory="none")
        assert calls == ["one", "two"]
        assert [call.args[0].feedback for call in bank.update.call_args_list] == [None, None]
        assert not (run / "scored.jsonl").exists()
        assert "reward" not in (run / "events.jsonl").read_text()
