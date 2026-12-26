from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock
import sys
import json
import pytest
from scripts import oracle_qa as oq, queue_e9 as queue, launch
from scripts.replay import save
from agentmemorybench.snapshots import digest
from agentmemorybench.environments import locomo
from agentmemorybench.evaluation import locomo as judge
from agentmemorybench.execution import event


def test_future():
    e = dict(kind="qa", qa_id="x", question="q")
    q = dict(question="q", evidence=["future"])
    with pytest.raises(ValueError, match="future"):
        list(oq.evidence(dict(history=2, events=[e]), ({}, {(2, "x"): q})))


def test_qa(tmp_path, monkeypatch):
    from tokenizers import Tokenizer, models

    tok = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(tok))
    src = tmp_path / "input"
    out = tmp_path / "result"
    public = tmp_path / "public"
    public.mkdir()
    monkeypatch.setattr(locomo, "PUBLIC", public)
    sessions = [
        dict(
            session_index=1,
            date_time="Sun",
            messages=[
                dict(dia_id="d1", speaker="X", text="Blue"),
                dict(dia_id="d2", speaker="Y", text="Red"),
                dict(dia_id="d3", speaker="Y", text="ignored"),
            ],
        )
    ]
    conv = []
    questions = []
    for hist, n in [(2, 97), (6, 102)]:
        conv.append(dict(conversation_idx=hist, sessions=sessions))
        refs = [
            dict(
                conversation_idx=hist,
                qa_id=f"{hist}_{i}",
                question="color?",
                answer=["secret"],
                evidence=["d2", "d1"],
            )
            for i in range(n)
        ]
        questions.extend(refs)
        ev = [dict(kind="session", session=1, text="Sun\nX: Blue\nY: Red\nY: ignored")]
        for r in refs:
            ev.extend(
                [
                    dict(kind="execution"),
                    dict(kind="qa", qa_id=r["qa_id"], question=r["question"]),
                ]
            )
        for task in sum(oq.TASKS.values(), []):
            for seed in (1, 2, 3):
                slug = f"{task}/seed-{seed}/locomo-{hist}"
                run = src / "runs" / slug
                run.mkdir(parents=True)
                f = src / "plans" / slug / "questions.jsonl"
                f.parent.mkdir(parents=True)
                f.write_text("".join(json.dumps(r) + "\n" for r in refs))
                events = [x for x in ev if x["kind"] != "execution" or task != "locomo"]
                save(run / "cost.json", dict(events=len(events)))
                save(
                    run / "manifest.json",
                    dict(
                        events=events,
                        seed=seed,
                        history=hist,
                        task=task,
                        judge=True,
                        judge_model=judge.MODEL,
                        model="test",
                        memory="none",
                        references_sha256=digest(f),
                        executable="claude",
                        effort="medium",
                        timeout=600,
                    ),
                )
    for name, data in [("questions", questions), ("conversations", conv)]:
        (public / (name + ".jsonl")).write_text(
            "".join(json.dumps(x) + "\n" for x in data)
        )
    cli = Mock(return_value=dict(exit_code=0, is_error=False, result="answer"))
    monkeypatch.setattr(event, "run_claude", cli)
    monkeypatch.setattr(
        judge, "online_judge", lambda p: nullcontext(lambda *a, **k: dict(llm_score=1))
    )
    for suite in oq.TASKS:
        args = [
            "oracle_qa",
            "--source",
            str(src),
            "--output",
            str(out),
            "--tokenizer",
            str(tok),
            "--memory",
            "oracle",
            "--model",
            "test",
            "--suite",
            suite,
        ]
        monkeypatch.setattr(sys, "argv", args + ["--plan-only"])
        oq.main()
        assert (
            json.loads((out / suite / "plan.json").read_bytes())["planned"]
            == oq.SIZES[suite]
        )
        monkeypatch.setattr(sys, "argv", args + ["--limit", "1"])
        oq.main()
        oq.main()
        assert json.loads((out / suite / "summary.json").read_bytes())["saved"] == 2
    assert cli.call_count == 6
    assert all(
        c.kwargs["memory"] == "Sun X: Blue\nSun Y: Red" for c in cli.call_args_list
    )


def test_launch(monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda p: True)
    monkeypatch.setattr(launch.os, "environ", dict(launch.os.environ))
    exe = Mock(side_effect=SystemExit)
    monkeypatch.setattr(launch.os, "execl", exe)
    for m, e in [("oracle", "stage1"), ("oracle", "single"), ("oracle", "stage2")]:
        c, env = queue.command(m, e, "smoke", 2)
        monkeypatch.setattr(sys, "argv", c[1:])
        with pytest.raises(SystemExit):
            launch.main()
        args = exe.call_args.args
        assert "scripts.oracle_qa" in args and args[args.index("--suite") + 1] == e
    for e in queue.DOMAINS:
        c, env = queue.command("none", e, "run", 1)
        assert Path(env["E9_OUT"]).name == ("e9-os-v2" if e == "os" else "e9")
        assert "--limit" not in c
