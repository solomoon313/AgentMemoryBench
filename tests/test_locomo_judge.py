"""Run the pinned evaluator against a local OpenAI-compatible endpoint."""

import json

import pytest

from agentmemorybench.evaluation import locomo
from agentmemorybench import batch, runner


@pytest.mark.skipif(not (locomo.SRC / "evaluate.py").exists(), reason="Run scripts/setup_judge.sh")
@pytest.mark.parametrize("label,expected", [("CORRECT", 1), ("WRONG", 0)])
def test_refined_evaluator(api, tmp_path, monkeypatch, label, expected):
    controller, requests, replies = api
    monkeypatch.setattr(locomo, "BASE_URL", controller.base_url)
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-only")
    message = {"role": "assistant", "content": json.dumps({"label": label})}
    replies.extend([(200, {"choices": [{"index": 0, "message": message}]}, None)] * 2)

    questions = tmp_path / "questions.json"
    predictions = tmp_path / "predictions.json"
    output = tmp_path / "scored.jsonl"
    rows = [
        {"qa_id": k, "question": "Which color?", "answer": ["Blue", "Azure"]}
        for k in ("exact", "empty", "paraphrase")
    ]
    questions.write_text(json.dumps(rows), encoding="utf-8")
    predictions.write_text(
        json.dumps(
            [
                {"qa_id": "exact", "predicted_answer": r"\boxed{Azure}"},
                {"qa_id": "empty", "predicted_answer": ""},
                {"qa_id": "paraphrase", "predicted_answer": "Final answer: Blue skies"},
            ]
        ),
        encoding="utf-8",
    )
    locomo.score(questions, predictions, output)

    results = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [item["llm_score"] for item in results] == [1, 0, expected]
    assert results[2]["llm_judge"] == "refined"
    assert results[2]["matched_answer"] == "Blue"
    assert results[2]["f1_score"] > 0 and results[2]["bleu_score"] > 0
    assert len(requests) == 2
    golds = set()
    for method, path, _, body in requests:
        assert (method, path) == ("POST", "/api/chat/completions")
        (prompt_message,) = body.pop("messages")
        assert body == {"model": "Qwen/Qwen3-14B", "temperature": 0, "enable_thinking": False}
        assert prompt_message["role"] == "user"
        prompt = prompt_message["content"]
        assert "Do NOT convert relative" in prompt
        assert "Generated answer: Blue skies" in prompt
        golds.add(prompt.split("Gold answer: ")[1].splitlines()[0])
    assert golds == {"Blue", "Azure"}

    # Replay the same three predictions online, with one hidden key prompt for the stream.
    requests.clear()
    for tokens in (11, 17):
        response = {"choices": [{"index": 0, "message": message}]}
        if expected or tokens == 11:
            response["usage"] = dict(
                prompt_tokens=tokens, completion_tokens=3, total_tokens=tokens + 3
            )
        replies.append((200, response, None))
    monkeypatch.delenv("SILICONFLOW_API_KEY")
    prompts = []
    monkeypatch.setattr(locomo, "getpass", lambda prompt: prompts.append(prompt) or "test-only")
    questions.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with locomo.online_judge(questions) as grade:
        assert len(prompts) == 1
        usage = [{}, {}, {}]
        online = [
            grade(item, usage=counter)
            for item, counter in zip(json.loads(predictions.read_text()), usage)
        ]
    assert online == results
    assert usage[:2] == [dict(judge_calls=0, judge_input_tokens=0, judge_output_tokens=0)] * 2
    assert usage[2] == dict(
        judge_calls=2,
        judge_input_tokens=28 if expected else None,
        judge_output_tokens=6 if expected else None,
    )
    assert len(prompts) == 1 and len(requests) == 2


@pytest.mark.skipif(not (locomo.SRC / "evaluate.py").exists(), reason="Run scripts/setup_judge.sh")
def test_judge_stops_at_six_and_resumes_saved_answer(api, tmp_path, monkeypatch):
    controller, requests, replies = api
    monkeypatch.setattr(locomo, "BASE_URL", controller.base_url)
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-only")
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    answers = []

    def answer(*args, **kwargs):
        answers.append(kwargs["question"])
        return dict(result="Blue skies", is_error=False, exit_code=0)

    monkeypatch.setattr(runner, "run_claude", answer)
    plan = tmp_path / "plans" / "db"
    plan.mkdir(parents=True)
    question = dict(qa_id="a", question="Which color?")
    events = [dict(kind="qa", **question), dict(kind="qa", qa_id="b", question="Next?")]
    (plan / "manifest.json").write_text(
        json.dumps(dict(task="db", seed=1, history=6, events=events))
    )
    refs = [
        dict(**question, answer=["Blue"]),
        dict(qa_id="b", question="Next?", answer=["Blue skies"]),
    ]
    (plan / "questions.jsonl").write_text("\n".join(map(json.dumps, refs)))
    args = dict(root=tmp_path, url="unused", model="local", retries=5)
    for attempt in (1, 2):
        replies.extend([(503 if attempt == 1 else 429, dict(error="Offline"), None)] * 6)
        assert batch.run_one("db", **args) == ("db", False)
        assert len(requests) == attempt * 6 and answers == ["Which color?"]
        assert not (tmp_path / "runs/db/cost.json").exists()
    message = dict(role="assistant", content=json.dumps(dict(label="CORRECT")))
    replies.append((200, {"choices": [{"index": 0, "message": message}]}, None))
    assert batch.run_one("db", **args) == ("db", True)
    assert len(requests) == 13 and answers == ["Which color?", "Next?"]
    assert json.loads((tmp_path / "runs/db/cost.json").read_text())["qa_correct"] == 2


@pytest.mark.skipif(not (locomo.SRC / "evaluate.py").exists(), reason="Run scripts/setup_judge.sh")
@pytest.mark.parametrize(
    "status,body,reason",
    [
        (401, {"message": "Unauthorized"}, "key"),
        (402, {"message": "Payment required"}, "balance"),
        (403, {"code": 30001, "message": "No credits"}, "balance"),
        (403, {"message": "Invalid API key"}, "key"),
        (403, {"message": "Model permission denied"}, None),
    ],
)
def test_judge_account_errors(api, tmp_path, monkeypatch, status, body, reason):
    controller, requests, replies = api
    monkeypatch.setattr(locomo, "BASE_URL", controller.base_url)
    monkeypatch.setenv("SILICONFLOW_API_KEY", "local-test")
    replies.append((status, body, None))
    refs = tmp_path / "questions.jsonl"
    refs.write_text(json.dumps(dict(qa_id="one", question="Colour?", answer=["blue"])))
    with locomo.online_judge(refs) as grade:
        with pytest.raises(RuntimeError) as error:
            grade(dict(qa_id="one", predicted_answer="navy"))
    assert isinstance(error.value, locomo.JudgePaused) == bool(reason)
    if reason:
        assert reason in str(error.value)
    assert len(requests) == 1
