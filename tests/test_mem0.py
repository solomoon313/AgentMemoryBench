"""Real Mem0 and local Qdrant, no remote model calls."""

import json
import threading
from importlib.util import find_spec

import pytest

from agentmemorybench.execution import event as event_module
from agentmemorybench.memories.base import MemoryEvent, MemoryQuery, MemoryUsage
from agentmemorybench.memories.mem0.memory import Mem0
from agentmemorybench.siliconflow import AccountPaused

pytestmark = pytest.mark.skipif(find_spec("mem0") is None, reason="install the mem0 extra")


def test_dated_writes_resume_and_read_metadata(tmp_path, services):
    from scripts.compare_mem0_writes import run

    turns = [[{"role": role, "content": "A short message"}] for role in ("user", "assistant")]
    services["answer"] = {"memory": [{"text": "James likes tennis."}]}
    first = run(tmp_path, turns[:1], "2022-03-17")
    assert first["calls"] == 1
    (tmp_path / "result.json").unlink()
    services["answer"] = {"memory": [{"text": "John likes running."}]}
    second = run(tmp_path, turns, "2022-03-17")
    assert [f["position"] for f in second["facts"]] == [0, 1]
    assert all(f["date"] == "2022-03-17" for f in second["facts"])
    assert second["tokens"] == 30
    assert run(tmp_path, turns, "2022-03-17") == second
    prompts = [data for url, data in services["calls"] if url.endswith("/completions")]
    assert len(prompts) == 2 and "James likes tennis" in str(prompts[-1])


def test_date_probe_changes_only_observation_date(services):
    from scripts.compare_mem0_inputs import trial

    messages = [{"role": "user", "content": "17 March 2022\nJames: I went bowling yesterday."}]
    control = trial(messages, None)
    dated = trial(messages, None, "2022-03-17")
    assert control["prompt_hash"] == dated["original_hash"]
    assert control["observation_date"] == control["current_date"] == dated["current_date"]
    assert dated["observation_date"] == "2022-03-17"
    first, second = [body for _, body in services["calls"]]
    field = "## Observation Date\n"
    first["messages"][-1]["content"] = first["messages"][-1]["content"].replace(
        field + control["current_date"], field + "2022-03-17"
    )
    assert first == second


def test_input_probe_isolates_first_writes(services, tmp_path):
    from agentmemorybench.environments.locomo import PUBLIC
    from scripts.compare_mem0_inputs import trial, variants

    if not PUBLIC.exists():
        pytest.skip("Run scripts/setup_judge.sh")
    inputs = variants()
    assert [len(messages) for messages, _ in inputs.values()] == [1, 37, 1]
    assert inputs["A"][0] == inputs["C"][0]
    assert {m["role"] for m in inputs["B"][0]} == {"user", "assistant"}
    results = [trial(*inputs[k]) for k in "ABCA"]
    assert len({row["prompt_hash"] for row in results}) == 3
    assert results[0]["prompt_hash"] == results[-1]["prompt_hash"]
    assert all(len(row["facts"]) == 2 for row in results)
    assert [url for url, _ in services["calls"]] == ["/v1/chat/completions"] * 4
    # Match the dated named-turn request.
    from contextlib import closing

    from agentmemorybench.environments.locomo import load_histories
    from agentmemorybench.memories.mem0.memory import session_inputs

    trial(inputs["B"][0], None, "2022-03-17")
    conversations = list(
        map(json.loads, (PUBLIC / "conversations.jsonl").read_text(encoding="utf8").splitlines())
    )
    histories = load_histories()
    for row in conversations:
        mapped = session_inputs(row)
        frozen = histories[row["conversation_idx"]].sessions
        assert set(mapped) == set(frozen.values())
        for raw in row["sessions"]:
            date, turns = mapped[frozen[raw["session_index"]]]
            assert len(turns) == len(raw["messages"])
    source = next(c for c in conversations if c["conversation_idx"] == 6)
    with closing(Mem0(tmp_path, 0, sessions=session_inputs(source))) as bank:
        session = histories[6].sessions[1]
        bank.update(
            MemoryEvent(0, "locomo", "session", [{"role": "user", "content": session}]),
            usage=MemoryUsage(),
        )
    prompts = [body for url, body in services["calls"] if url.endswith("/completions")]
    assert prompts[-2] == prompts[-1]


@pytest.fixture
def services(monkeypatch):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from agentmemorybench.memories.mem0 import memory

    monkeypatch.setenv("SILICONFLOW_API_KEY", "judge-test")
    monkeypatch.setenv("MEM0_SILICONFLOW_API_KEY", "mem0-test")
    calls = []
    facts = [{"text": "James plays tennis"}, {"text": "James has a dog"}]
    state = dict(answer={"memory": facts}, calls=calls, error=None, bad_rank=False)

    def reply(path, data):
        calls.append((path, data))
        if path == "/v1/embeddings":
            result = dict(
                object="list",
                model=data["model"],
                usage=dict(prompt_tokens=8, total_tokens=8),
                data=[
                    dict(index=i, object="embedding", embedding=[1.0] + [0.0] * 1023)
                    for i in range(len(data["input"]))
                ],
            )
        elif path == "/v1/chat/completions":
            if state["error"]:
                return state["error"], {"error": {"message": "failed"}}
            result = dict(
                id="one",
                object="chat.completion",
                created=1,
                model=data["model"],
                choices=[
                    dict(
                        index=0,
                        finish_reason="stop",
                        message=dict(role="assistant", content=json.dumps(state["answer"])),
                    )
                ],
                usage=dict(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )
        else:
            assert path == "/v1/rerank"
            if state["bad_rank"]:
                return 503, {}
            result = dict(
                results=[
                    dict(index=i, relevance_score=score)
                    for score, i in sorted(
                        [(0.9 if "dog" in t else 0.1, i) for i, t in enumerate(data["documents"])],
                        reverse=True,
                    )
                ],
                usage=dict(total_tokens=18),
            )
        return 200, result

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path == "/v1/chat/completions":
                assert self.headers["Authorization"] == "Bearer mem0-test"
            status, body = reply(
                self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/v1"
        monkeypatch.setattr(memory.siliconflow, "BASE_URL", url)
        monkeypatch.setitem(memory.retrieval.ENDPOINTS, "local", url)
        monkeypatch.setattr(memory.retrieval, "RERANK_URL", url + "/rerank")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield state
        server.shutdown()


def test_mem0_restore(tmp_path, services):
    slots = threading.BoundedSemaphore(1)
    bank = Mem0(tmp_path, 0, slots)
    event = MemoryEvent(
        0, "locomo", "session", [{"role": "user", "content": "17 March\nJames: tennis and a dog."}]
    )
    u = MemoryUsage()
    bank.update(event, usage=u)
    assert (u.actual_writes, u.llm_calls, u.llm_input_tokens, u.llm_output_tokens) == (2, 1, 10, 5)
    assert u.embedding_tokens > 0
    services["answer"] = {"memory": []}
    bank.update(
        MemoryEvent(1, "os-std", "execution", [{"role": "tool", "content": "failed"}], 0),
        usage=MemoryUsage(),
    )
    bank.close()
    prompts = [data for path, data in services["calls"] if path.endswith("/completions")]
    assert (
        len(prompts) == 2
        and prompts[0]["temperature"] == 0
        and prompts[0]["enable_thinking"] is False
    )
    assert "James: tennis" in str(prompts[0]) and "feedback=0" in str(prompts[1])
    assert slots.acquire(blocking=False)
    slots.release()
    # Simulate a crash after copying snapshot 2 but before its .done.json.
    bank = Mem0(tmp_path, 1, slots)
    query = MemoryQuery(1, "locomo", "What pet?")
    u = MemoryUsage()
    items = bank.search(query, usage=u)
    assert [i.content for i in items] == ["James has a dog", "James plays tennis"]
    assert all(i.source_positions == (0,) for i in items)
    assert (u.rerank_calls, u.rerank_tokens) == (1, 18)
    services["bad_rank"] = True
    with pytest.raises(Exception, match="503"):
        bank.search(query, usage=MemoryUsage())
    services["answer"] = {"wrong": []}
    with pytest.raises(Exception, match="Invalid Mem0"):
        bank.update(MemoryEvent(1, "locomo", "qa", [], 0), usage=MemoryUsage())
    services["error"] = 402
    with pytest.raises(AccountPaused, match="Mem0"):
        bank.update(MemoryEvent(1, "locomo", "qa", [], 0), usage=MemoryUsage())
    bank.close()
    (tmp_path / "other").mkdir()
    other = Mem0(tmp_path / "other", 0)
    assert other.search(query, usage=MemoryUsage()) == []
    other.close()


def test_runner_resumes_mem0_write_without_regrading(tmp_path, services, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import MagicMock

    from tokenizers import Tokenizer, models

    from agentmemorybench import runner

    path = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"UNK": 0}, unk_token="UNK")).save(str(path))
    stamp = "3:47 pm on 17 March, 2022"
    raw = dict(
        conversation_idx=6,
        speaker_a="James",
        speaker_b="John",
        sessions=[
            dict(
                date_time=stamp,
                messages=[
                    dict(speaker="John", text="Hello"),
                    dict(speaker="James", text="I have a dog."),
                ],
            )
        ],
    )
    (tmp_path / "conversations.jsonl").write_text(json.dumps(raw))
    events = [
        dict(kind="session", session=1, text=stamp + "\nJohn: Hello\nJames: I have a dog."),
        dict(kind="qa", question="Which pet?", qa_id="a"),
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(task="db", history=6, seed=1, events=events)))
    (tmp_path / "questions.jsonl").write_text("secret-reference")
    answers, grades = [], []

    def answer(session, *, memory, **kwargs):
        answers.append(memory)
        return dict(result="guess", exit_code=0, is_error=False)

    def grade(prediction, *, usage):
        grades.append(prediction["qa_id"])
        services["error"] = 503
        usage["judge_calls"] = 1
        return dict(llm_score=0, answer="secret-reference")

    monkeypatch.setattr(runner, "online_judge", lambda _, **kwargs: nullcontext(grade))
    monkeypatch.setattr(event_module, "run_claude", answer)
    pause = threading.Event()
    judge_slots, memory_slots = MagicMock(), MagicMock()
    run = tmp_path / "run"
    settings = dict(
        model="test",
        memory="mem0",
        judge=True,
        tokenizer=path,
        resume_dir=run,
        global_pause=pause,
        judge_slots=judge_slots,
        memory_slots=memory_slots,
        data=tmp_path,
    )
    with pytest.raises(Exception, match="503"):
        runner.run_stream(manifest, tmp_path, None, retries=1, **settings)
    assert pause.is_set() and (run / "checkpoints/000001.ready.json").is_file()
    assert json.loads((run / "scored.jsonl").read_text())["llm_score"] == 0
    assert len([p for p, _ in services["calls"] if p.endswith("/completions")]) == 3
    pause.clear()
    services.update(error=None, answer={"memory": [{"text": "The prediction was incorrect."}]})
    runner.run_stream(manifest, tmp_path, None, **settings)
    assert grades == ["a"] and len(answers) == 1 and "dog" in answers[0]
    assert answers[0].count("[Conversation date: 2022-03-17]") == 2
    prompts = [
        body["messages"][-1]["content"]
        for url, body in services["calls"]
        if url.endswith("/completions")
    ]
    assert "John: Hello" in prompts[0] and "user: James: I have a dog." in prompts[0]
    assert "## Observation Date\n2022-03-17" in prompts[0]
    assert "## Observation Date\n2022-03-17" not in prompts[-1]
    assert "feedback=0" in str(services["calls"]) and "secret-reference" not in str(
        services["calls"]
    )
    total = json.loads((run / "cost.json").read_text())["total"]
    assert total["memory_llm_tokens"] == 30 and total["rerank_tokens"] == 18
    assert total["actual_writes"] == 3 and total["judge_calls"] == 1
    assert total["memory_llm_calls"] == 2 and total["rerank_calls"] == 1
    assert total["snapshot_elapsed_s"] > 0
    assert total["update_excl_snapshot_s"] + total["snapshot_elapsed_s"] == pytest.approx(
        total["update_elapsed_s"]
    )
    assert memory_slots.__enter__.call_count == memory_slots.__exit__.call_count == 4
    judge_slots.__enter__.assert_not_called()
    from agentmemorybench.memories.runtime import StreamContext
    from agentmemorybench.snapshots import snapshot_view

    view = StreamContext(run, [], None, "local", memory_slots, {}, tmp_path, 16384)
    with snapshot_view(view, 100) as search:
        assert search(MemoryQuery(0, "locomo", "Which pet?"), usage=MemoryUsage())
    assert grades == ["a"] and len(answers) == 1
