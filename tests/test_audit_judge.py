import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.audit_judge import metrics


def test_agreement():
    rows = [dict(old=a, new=b, calls=c) for a, b, c in [(0, 1, 1), (1, 1, 0), (0, 0, 1), (1, 0, 1)]]
    report = metrics(rows)
    assert report["kappa"] == report["delta_pp"] == 0
    assert report["agreement"] == 0.5
    assert report["llm_agreement"] == 1 / 3
    assert metrics(rows[1:2])["kappa"] is None


@pytest.mark.skipif(
    not Path(".venv/locomo-refined/src/evaluate.py").exists(), reason="Install judge"
)
def test_paired_audit(tmp_path, api):
    controller, requests, replies = api
    for stage in ("stage1", "stage2"):
        for method in ("", "streamicl", "chunk-rag"):
            path = tmp_path / stage / "runs" / method / "db/seed-1/locomo-6/scored.jsonl"
            path.parent.mkdir(parents=True)
            row = dict(
                qa_id="a",
                question="Which color?",
                answer=["blue"],
                predicted_answer="green",
                llm_score=1,
            )
            path.write_text(json.dumps(row))
            message = {"role": "assistant", "content": json.dumps({"label": "WRONG"})}
            replies.append((200, {"choices": [{"index": 0, "message": message}]}, None))
    out = tmp_path / "audit"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.audit_judge",
            str(tmp_path),
            "--output",
            str(out),
            "--count",
            "1",
        ],
        env=dict(os.environ, AMB_JUDGE_URL=controller.base_url, AMB_JUDGE_API_KEY="test"),
        check=True,
    )
    result = json.loads((out / "summary.json").read_text())
    assert len(result["groups"]) == 6
    assert all(g["correct_to_wrong"] == 1 for g in result["groups"].values())
    assert all(r[3]["chat_template_kwargs"] == {"enable_thinking": False} for r in requests)
    assert json.loads(path.read_text())["llm_score"] == 1
