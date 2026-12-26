import json
from scripts import difficulty_e9 as d
import pytest


def test_partial_results_and_seed_repetition(tmp_path, monkeypatch):
    for f in ("targets.jsonl", "sources.json"):
        (tmp_path / f).write_text("{}")
    target = dict(environment="os", source_ids=["os-std/1"])
    jobs = [
        dict(
            stream=f"balanced-5/seed-{s}/locomo-2", target_id="os-1", positions=[1], marks=[80, 100]
        )
        for s in (1, 2)
    ]
    monkeypatch.setattr(d, "panel", lambda p: ({}, {"os-1": target}, {"os": jobs}))
    folder = tmp_path / "transfer/e9-os-v2/runs/none/os"
    folder.mkdir(parents=True)
    todo = [
        dict(stream=j["stream"], target_id="os-1", sources=[1], mark=m)
        for j in jobs
        for m in j["marks"]
    ]
    (folder / "plan.json").write_text(
        json.dumps(
            dict(
                method="none",
                data=d.digest(tmp_path / "targets.jsonl"),
                sources=d.digest(tmp_path / "sources.json"),
                jobs=todo,
            )
        )
    )

    def result():
        rows, probes = d.audit(tmp_path, tmp_path)
        assert rows[0]["missing"] == 4 - len(probes)
        return rows[0]["group"]

    assert result() == "unseen"
    for i, group in enumerate(("single_fail", "zero_one_seed", "zero_multi_seed", "low_mixed")):
        j = todo[i]
        p = folder / j["stream"] / f"{j['mark']:03d}" / "os-1.json"
        p.parent.mkdir(parents=True)
        score = 1 if i == 3 else 0.5
        r = dict(
            j,
            **target,
            seed=1 + i // 2,
            method="none",
            cost={},
            reward=score,
            record=dict(written=False, reward=score, status="completed"),
        )
        p.write_text(json.dumps(r))
        assert result() == group
    r["record"]["status"] = "timeout"
    p.write_text(json.dumps(r))
    assert result() == "review"
    r["record"]["written"] = True
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="Unexpected result"):
        result()
