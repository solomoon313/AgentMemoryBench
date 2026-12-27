"""Exercise real E9 orchestration using tiny local fixtures, without model or Docker calls."""

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from scripts import transfer, verify_transfer
from scripts.replay import save
from agentmemorybench.evaluation.transfer import bind, summarize
from agentmemorybench.snapshots import Snapshots, digest
from agentmemorybench.execution import event
from agentmemorybench.agents import claude_code
from agentmemorybench.memories.no_memory.memory import NoMemory


def test_pairs_and_sample_variance():
    rows = [
        dict(seed=s, history=2, target_id=k, mark=m, kind="execution", environment="db", reward=v)
        for s, k, m, v in [
            (1, "a", 20, 0.5),
            (1, "a", 40, 1),
            (1, "b", 40, 0),
            (2, "a", 20, 1),
            (2, "a", 40, 1),
        ]
    ]
    stats = summarize(rows)["db"]
    assert stats["snapshots"][20]["success"]["mean"] == 0.5
    assert stats["snapshots"][20]["reward"]["mean"] == 0.75
    assert stats["paired_success_change"]["20-40"] == dict(
        n=2, streams=2, by_seed={"1": 1, "2": 0}, mean=0.5, variance=0.5
    )


def test_all_sources_and_history_required():
    spec = dict(history=2, events=[dict(kind="qa", qa_id=str(i)) for i in range(5)])
    x = dict(environment="locomo", target_id="q", source_ids=["0", "2"], initial=dict(history=2))
    assert [j["mark"] for j in bind(spec, [x])] == [60, 80, 100]
    assert not bind(spec, [dict(x, source_ids=["0", "no"]), dict(x, initial=dict(history=6))])
    with pytest.raises(ValueError):
        bind(spec, [dict(x, source_ids=["0"] * 2)])


ADAPTER = """
class Episode:
    def __init__(self,row):
        self.initial=dict(messages=[dict(role='system',content='sys'),dict(role='user',content=row['prompt'])],
           tools=[dict(type='function',function=dict(name='read',parameters=dict(type='object')))])
        self.used=False
    def interact(self,m):
        assert not self.used
        self.used=True
        return dict(status='completed',finish=True,reward=0.75,messages=[])
    def close(self):
        pass
def open_task(row):return Episode(row)
def verify(row):return dict(passed=True)
"""


def suite(root, domain="os"):
    data = root / "data"
    src = root / "stage2"
    (data / domain).mkdir(parents=True)
    (data / domain / "native.py").write_text(ADAPTER)
    rows = [
        dict(
            target_id="os-1",
            environment=domain,
            source_ids=[f"{domain}-std/3"],
            prompt="new goal",
            initial={},
            reference={"answer": "never expose"},
        ),
        dict(
            target_id="locomo-2",
            environment="locomo",
            source_ids=["q2"],
            prompt="new question",
            category="4",
            initial={"history": 2},
            reference=dict(
                answer="hidden",
                evidence=[dict(date="Monday", speaker="J", text="Blue", dia_id="D1:1")],
            ),
        ),
    ]
    (data / "targets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    save(data / 'accepted.json', [r['target_id'] for r in rows])
    registry = {}
    for s in [1, 2, 3]:
        for h in [2, 6]:
            slug = f"balanced-5/seed-{s}/locomo-{h}"
            run = src / "runs" / slug
            run.mkdir(parents=True)
            events = [dict(kind="qa", qa_id=f"q{h}")] + [
                dict(kind="execution", task=f"{domain}-std", index=i) for i in range(4)
            ]
            registry[slug] = {"0": f"q{h}", **{str(i + 1): f"{domain}-std/{i}" for i in range(4)}}
            spec = dict(
                memory="none",
                model="test",
                judge=True,
                judge_model=transfer.MODEL,
                task="balanced-5",
                seed=s,
                history=h,
                events=events,
                effort="medium",
                executable="claude",
                timeout=60,
            )
            save(run / "manifest.json", spec)
            save(run / "cost.json", dict(events=5))
            series = Snapshots(run)
            for i in range(5):
                series.record({"record": {"position": i}})
    save(data / "sources.json", registry)
    save(src / "batch.json", dict(streams=list(registry), settings={"suite": "stage2"}))
    return data, src, rows


def test_transfer_smoke(tmp_path, monkeypatch):
    data, src, rows = suite(tmp_path)
    frozen = {p: digest(p) for p in src.rglob("*") if p.is_file()}
    out = tmp_path / "output"
    monkeypatch.setattr(NoMemory, "update", Mock(side_effect=AssertionError))
    calls = []

    def cli(session, **kw):
        if session:
            assert session.messages[-1]["content"] == "new goal"
            session.call_tool("read")
        else:
            assert kw["question"] == "new question"
        calls.append(kw["memory"])
        return dict(exit_code=0, is_error=False, result="test", agent_elapsed_s=1)

    monkeypatch.setattr(event, "run_claude", cli)
    monkeypatch.setattr(claude_code, "run_claude", cli)
    monkeypatch.setattr(
        transfer, "online_judge", lambda path: nullcontext(lambda *a, **k: dict(llm_score=1))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "transfer",
            "--memory",
            "none",
            "--source",
            str(src),
            "--output",
            str(out),
            "--data",
            str(data),
            "--model",
            "test",
            "--tokenizer",
            "unused",
            "--environment", "locomo", "--plan-only",
        ],
    )
    transfer.main()
    assert calls == []
    sys.argv[-1:] = ["--limit", "2"]
    transfer.main()
    assert len(calls) == 2
    del sys.argv[-2:]
    transfer.main()
    sys.argv[-1] = "os"
    with pytest.raises(SystemExit):
        transfer.main()
    proof = tmp_path / "verification"
    assert verify_transfer.check(data, proof, "os", rows)["passed"] == 1
    sys.argv.extend(["--verified", str(proof)])
    transfer.main()
    sys.argv.append("--report-only")
    transfer.main()
    assert calls == [""] * 21
    folder = out / "none/os"
    assert json.loads((folder / "summary.json").read_bytes())["complete"]
    results = list(map(json.loads, (folder / "cases.jsonl").read_bytes().splitlines()))
    assert all(r["cost"]["update_calls"] == 0 for r in results)
    assert sum(r["success"] for r in results) == 0
    assert all(r["reward"] == 0.75 for r in results if r["kind"] == "execution")
    sys.argv.pop()
    sys.argv.append("--calibrate-once")
    transfer.main()
    transfer.main()
    assert len(calls) == 22  # One distinct OS target, including resume.
    single = out / "calibrate-once/none/os"
    assert json.loads((single / "cases.jsonl").read_bytes())["mark"] == 100
    assert json.loads((single / "summary.json").read_bytes())["metrics"]["strict_sr"] == 0
    sys.argv.pop()
    sys.argv[2] = "oracle"
    sys.argv[sys.argv.index("--environment")+1] = "locomo"
    tok = SimpleNamespace(
        no_padding=lambda: None,
        no_truncation=lambda: None,
        encode=lambda *a, **k: SimpleNamespace(ids=[1]),
    )
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda p: tok)),
    )
    transfer.main()
    assert calls[22:] == ["Monday J: Blue"] * 15
    from scripts.compare_transfer import compare

    matched = compare(out/"none/locomo", out / "oracle/locomo")
    assert matched["matched"] == 15 and matched["method_only"] == 0
    assert all(row["mean"] == 0 for row in matched["success_delta"])
    assert frozen == {p: digest(p) for p in src.rglob("*") if p.is_file()}
    assert verify_transfer.check(data, tmp_path / "verification", "os", rows)["passed"] == 1
    assert (
        transfer.materialize({"variants": {"2": {"prompt": "seed two"}}}, 2)["prompt"] == "seed two"
    )


@pytest.mark.parametrize("memory", ["recent-context", "streamicl", "chunk-rag"])
def test_new_question_uses_frozen_prefix_only(tmp_path, monkeypatch, memory):
    from agentmemorybench.memories.retrieval import RetrievalMemory
    from agentmemorybench.memories.runtime import StreamContext
    from tokenizers import Tokenizer, models, pre_tokenizers

    events = [dict(kind="qa", question="old", qa_id=str(i)) for i in range(5)]
    spec = dict(
        task="balanced-5",
        seed=1,
        history=2,
        memory=memory,
        model="test",
        events=events,
        effort="medium",
        timeout=1,
        executable="claude",
    )
    (tmp_path / "checkpoints").mkdir()
    save(tmp_path / "manifest.json", spec)
    series = Snapshots(tmp_path)
    for i in range(5):
        item = dict(
            record=dict(position=i),
            entries=[dict(position=i, content=f"fact{i}", vector=[1.0], chunk=None)],
        )
        save(tmp_path / "checkpoints" / f"{i:06d}.done.json", item)
        series.record(item)
    tok = Tokenizer(models.WordLevel({"?": 0}, unk_token="?"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    ctx = StreamContext(tmp_path, [], tok, "local", None, spec, tmp_path, 16384)
    monkeypatch.setattr(RetrievalMemory, "embed", lambda self, texts, usage: [[1.0]])

    def respond(_, question, memory, **kw):
        assert question == "novel" and "fact0" in memory and "fact1" in memory
        assert "fact2" not in memory and "gold" not in memory
        return dict(exit_code=0, is_error=False, result="prediction")

    monkeypatch.setattr(event, "run_claude", respond)
    monkeypatch.setattr(RetrievalMemory, "update", Mock(side_effect=AssertionError))
    row = dict(
        target_id="locomo-test",
        environment="locomo",
        prompt="novel",
        reference={"answer": "gold"},
        source_ids=["1"],
    )
    job = dict(
        stream="balanced-5/seed-1/locomo-2", target_id=row["target_id"], sources=[1], mark=40
    )
    for _ in range(2):
        r = transfer.evaluate(
            ctx,
            job,
            row,
            tmp_path / "results",
            None,
            lambda *a, **kw: dict(llm_score=1),
            SimpleNamespace(memory=memory, retries=0),
        )
        assert r["record"]["qa_id"] == "locomo-test" and r["cost"]["actual_writes"] == 0
    assert spec["events"][1]["question"] == "old"


@pytest.mark.parametrize("domain", ["kg", "webshop"])
def test_calibrate_late_domains(tmp_path, monkeypatch, domain):
    data, src, _ = suite(tmp_path, domain)
    out = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", [
        "transfer", "--memory", "none", "--source", str(src), "--output", str(out),
        "--data", str(data), "--model", "test", "--tokenizer", "unused",
        "--environment", domain, "--plan-only", "--calibrate-once",
    ])
    transfer.main()
    plan = json.loads((out / "calibrate-once/none" / domain / "plan.json").read_bytes())
    assert len(plan["jobs"]) == 1
    assert plan["jobs"][0]["mark"] == 100
    assert plan["jobs"][0]["stream"] == "balanced-5/seed-1/locomo-2"
    sys.argv.pop()
    transfer.main()
    full = json.loads((out / "none" / domain / "plan.json").read_bytes())
    assert len(full["jobs"]) == 6

@pytest.mark.parametrize("method", ["streamicl", "awm", "xskill"])
def test_match_no_memory(tmp_path, monkeypatch, method):
    data, src, _ = suite(tmp_path)
    out = tmp_path / "output"
    argv = ["transfer", "--memory", "none", "--source", str(src), "--output", str(out),
            "--data", str(data), "--model", "test", "--tokenizer", "unused",
            "--environment", "os", "--plan-only", "--calibrate-once"]
    monkeypatch.setattr(sys, "argv", argv)
    transfer.main()
    ref = out / "calibrate-once/none/os/plan.json"
    before = digest(ref)
    planner = transfer.plan

    def fake_context(args, targets):
        contexts, jobs, manifest = planner(SimpleNamespace(**{**vars(args), "memory": "none"}), targets)
        manifest["method"] = method
        return contexts, jobs, manifest

    monkeypatch.setattr(transfer, "plan", fake_context)
    argv[2] = method
    argv[-1:] = ["--match-none", str(ref)]
    transfer.main()
    result = json.loads((out / "calibrate-once" / method / "os/plan.json").read_bytes())
    assert digest(ref) == result["baseline_sha256"] == before
    assert result["jobs"] == json.loads(ref.read_bytes())["jobs"]
    changed = json.loads(ref.read_bytes())
    changed["jobs"][0]["mark"] = 80
    save(ref, changed)
    with pytest.raises(SystemExit):
        transfer.main()
