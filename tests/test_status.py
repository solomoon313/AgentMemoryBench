import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

from agentmemorybench import status


def test_xskill_live_progress(tmp_path, monkeypatch):
    monkeypatch.setattr(status, "hardware", lambda: [])
    args = SimpleNamespace(
        memory=["xskill"],
        seeds=[1],
        suite="smoke",
        model="test",
        jobs=1,
        judge_jobs=1,
        memory_jobs=1,
        retries=0,
        resume=None,
    )
    slug = "db/seed-1/locomo-6"
    name = "xskill/" + slug
    plan = tmp_path / "plans" / slug
    plan.mkdir(parents=True)
    (plan / "manifest.json").write_text('{"events":[{"kind":"session"},{"kind":"qa"}]}')
    monitor = status.Monitor(tmp_path, {name: (slug, "xskill")}, args)
    monitor.update(name, 0, 2, "session write", "running", None, None, None)
    live = status.progress_file(tmp_path / "runs" / name)
    try:
        live.write_text(
            json.dumps(dict(event="traj_000000", stage="cluster", progress="1/3", call=4))
        )
        monitor.write("RUNNING")
        assert "cluster 1/3 · 4 calls" in monitor.path.read_text(encoding="utf8")
    finally:
        live.unlink(missing_ok=True)


def test_resource_metrics_and_missing_services(monkeypatch):
    monkeypatch.setattr(status.subprocess, "check_output", lambda *a, **kw: "0, 55, 83294, 97871\n")
    metrics = b'vllm:num_requests_running{engine="0"} 3\nvllm:num_requests_waiting{engine="0"} 1\nvllm:kv_cache_usage_perc{engine="0"} 0.25\n'
    monkeypatch.setattr(status, "urlopen", lambda *a, **kw: io.BytesIO(metrics))
    lines = status.hardware()
    assert "| 0 | 55% | 83294 / 97871 |" in lines
    assert "| 0 | 3.0 | 1.0 | 25.0% |" in lines
    monkeypatch.setattr(status.subprocess, "check_output", Mock(side_effect=FileNotFoundError))
    monkeypatch.setattr(status, "urlopen", Mock(side_effect=TimeoutError))
    assert "\n".join(status.hardware()).count("Unavailable") == 2


def test_snapshot_recovery_weighting_and_pause(tmp_path, monkeypatch):
    sample = Mock(return_value=["hardware ok"])
    monkeypatch.setattr(status, "hardware", sample)
    args = SimpleNamespace(
        memory=["none"],
        seeds=[1, 2],
        suite="controlled",
        model="test",
        jobs=2,
        judge_jobs=1,
        retries=5,
        embedding_backend="local",
        memory_tokens=16384,
        resume=None,
    )
    jobs = {}
    for seed, user in [(1, 6), (2, 6), (1, 2)]:
        slug = f"db/seed-{seed}/locomo-{user}"
        jobs[slug] = (slug, "none")
        plan = tmp_path / "plans" / slug
        plan.mkdir(parents=True)
        (plan / "manifest.json").write_text(
            json.dumps({"events": [dict(kind=k) for k in ["session", "qa", "execution"]]})
        )
        run = tmp_path / "runs" / slug
        run.mkdir(parents=True)
        if user == 6:
            cost = dict(
                by_kind=dict(qa=dict(count=1), execution=dict(count=1)),
                qa_correct=1,
                execution_successes=0,
                total={},
            )
            (run / "cost.json").write_text(json.dumps(cost))
        else:
            (run / "events.jsonl").write_text(json.dumps(dict(kind="qa", reward=0, cost={})))
    monitor = status.Monitor(tmp_path, jobs, args)
    monitor.write("INITIALIZING")
    stats = monitor.stats[slug].copy()
    monitor.update(slug, 2, 3, "Ready", "running", None, stats, None)
    monitor.write("RUNNING")
    text = monitor.path.read_text(encoding="utf-8")
    assert "5/6" in text and "50.0%∗" in text and "2/3" in text
    assert "INITIALIZING" not in text and "hardware ok" in text
    monitor.update(slug, 2, 3, "QA judge retry 1/5", "running", None, None, None)
    monitor.update(slug, 2, 3, "QA judge retry 1/5", "paused", "HTTP 400", None, None)
    monitor.write("PAUSED")
    text = monitor.path.read_text(encoding="utf-8")
    assert "HTTP 400" in text and "Resume after exit" in text
    assert "| QA judge | 1 | 1 |" in text
    assert sample.call_count == 1
    monitor.next_refresh = 0
    monitor.write("PAUSED")
    assert sample.call_count == 2


def test_live_memory_latency_uses_hook_counts():
    from collections import Counter

    counts = Counter()
    costs = dict(
        search_calls=2,
        update_calls=3,
        search_elapsed_s=0.5,
        update_excl_snapshot_s=2.625,
        snapshot_elapsed_s=0.375,
        memory_llm_calls=3,
        embedding_calls=4,
        rerank_calls=2,
    )
    status.add_counts(counts, costs, 1, 1, 1, 0)
    line = status.pooled_metrics({"mem0": counts})[-1]
    assert line.endswith("| 250.00 | 875.00 | 125.00 | 3 | 4 | 2 |")


def test_partial_tokens_live_and_restored():
    from collections import Counter

    live, restored = Counter(), Counter()
    status.add_counts(live, dict(agent_tokens=1500), 1, 0, 1, 0)
    status.add_counts(live, dict(agent_tokens=None), 0, 1, 0, 0)
    status.add_counts(
        restored,
        dict(agent_tokens=None),
        1,
        1,
        1,
        0,
        coverage=dict(agent_tokens_covered=1, known_agent_tokens=1500),
    )
    for counts in (live, restored):
        assert "1,500 (1/2)" in "\n".join(status.pooled_metrics({"none": counts}))
