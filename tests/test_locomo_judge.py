"""Run the pinned evaluator against a local OpenAI-compatible endpoint."""

import json

import pytest

from agentmemorybench.evaluation import locomo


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
    replies.extend([(200, {"choices": [{"index": 0, "message": message}]}, None)] * 2)
    monkeypatch.delenv("SILICONFLOW_API_KEY")
    prompts = []
    monkeypatch.setattr(locomo, "getpass", lambda prompt: prompts.append(prompt) or "test-only")
    questions.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with locomo.online_judge(questions) as grade:
        assert len(prompts) == 1
        online = [grade(item) for item in json.loads(predictions.read_text())]
    assert online == results
    assert len(prompts) == 1 and len(requests) == 2
