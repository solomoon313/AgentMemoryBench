"""Exercise both judge labels through SiliconFlow using only synthetic examples."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from agentmemorybench.evaluation.locomo import MODEL, score


def main():
    with TemporaryDirectory() as folder:
        questions = Path(folder) / "questions.json"
        predictions = Path(folder) / "predictions.json"
        output = Path(folder) / "scored.json"
        question = {"question": "Which color did Mira choose?", "answer": ["Blue"]}
        cases = {"paraphrase": "She chose the blue one.", "wrong": "Red"}
        questions.write_text(json.dumps([dict(question, qa_id=q) for q in cases]), encoding="utf-8")
        predictions.write_text(
            json.dumps([{"qa_id": q, "predicted_answer": a} for q, a in cases.items()]),
            encoding="utf-8",
        )
        score(questions, predictions, output)
        results = json.loads(output.read_text(encoding="utf-8"))
        scores = {row["qa_id"]: row["llm_score"] for row in results}
        print(MODEL, scores)
        if scores != {"paraphrase": 1, "wrong": 0}:
            raise SystemExit("Unexpected LoCoMo-Refined scores")
        print("PASS LoCoMo-Refined judge")


if __name__ == "__main__":
    main()
