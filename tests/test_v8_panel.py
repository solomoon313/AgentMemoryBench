import json
from types import SimpleNamespace

from judge_v8 import __main__ as batch
from judge_v8.judge import Judge
from judge_v8.evidence import side
from scripts.replay_flip_audit import PREFIX, SEP


def test_terminal_pair_and_freeze(tmp_path, monkeypatch):
    src = tmp_path / "src"
    root = tmp_path / "memory-Qwen3.5-9B/stage2/mem0"
    out = tmp_path / "out"
    out.mkdir()
    a = dict(reward=0, checkpoint="x", trace="t")
    b = dict(reward=1, round=80, result="y", trace="u")
    c = dict(
        method="mem0",
        stream="s",
        kind="execution",
        target_id="os-std/3",
        source_position=4,
        segment=80,
        online=a,
        replay=[b],
    )
    prompt = PREFIX + "test" + SEP + "question"
    initial = dict(messages=[dict(role="user", content=prompt)])
    failed = dict(
        capture="messages-v1",
        task="os-std",
        index=3,
        initial=initial,
        turns=[dict(action=dict(content="<tool>run</tool>"))],
        cli=dict(result="<tool>run</tool>"),
        status="agent stopped early",
        reward=0,
        worker=dict(turns=[], request="question"),
    )
    fn = dict(name="run", arguments="{}")
    worker = dict(
        action=dict(tool_calls=[dict(function=fn)]),
        response=dict(finish=True, reward=1, status="completed", messages=["private gold"]),
    )
    tool = dict(type="tool_use", id="1", name="mcp__amb__run", input={})
    action = dict(action=dict(content=[tool]), response=dict(messages=[]))
    success = dict(
        failed,
        turns=[action, dict(capture_error="ReadError")],
        reward=1,
        status="completed",
        worker=dict(request="question", turns=[worker]),
        cli=dict(is_error=True, subtype="TimeoutExpired"),
    )
    for base, file, t, trace in [(src, "x", "t", failed), (root, "y", "u", success)]:
        (base / "s").mkdir(parents=True)
        batch.save(
            base / "s" / file,
            dict(
                record=dict(
                    task="os-std",
                    index=3,
                    reward=trace["reward"],
                    kind="execution",
                    position=4,
                    injected_chars=4,
                )
            ),
        )
        batch.save(base / "s" / t, trace)
    batch.save(root / "summary.json", {})
    monkeypatch.setattr(batch, "panel", lambda root: (src, [c]))
    args = SimpleNamespace(first=None, methods=["mem0"], root=tmp_path, out=out)
    batch.prepare(args)
    panel = batch.read(out / "mem0/panel.json")
    (entry,) = panel["items"]
    assert not entry["review"]
    assert entry["flags"] == {"A": ["text_exit"], "B": ["post_terminal_error"]}
    item = batch.read(out / "mem0" / (entry["id"] + ".json"))
    assert "private gold" not in json.dumps(item)
    assert [e["kind"] for e in item["case"]["A"]["events"]] == ["memory", "answer", "observation"]
    j = Judge(item)
    assert "mem0" not in j.user
    assert "test" not in j.user
    assert "<tool>run</tool>" in j.user
    batch.prepare(args)
    assert batch.report(out, ["mem0"])[0][0]["pending"] == 1
    panel["counts"]["execution"].update(FF=29, SS=30)
    batch.save(out / "mem0/panel.json", panel)
    (out / "mem0/results").mkdir()
    batch.save(
        out / "mem0/results" / (entry["id"] + ".json"),
        dict(seconds=1, digest=entry["digest"], verdict=dict(label="related", effect="harm")),
    )
    stats = batch.report(out, ["mem0"])[0][0]
    assert stats["helpful_count"] == 1 and stats["harmful_count"] == 0
    assert stats["related_pct"] is None and stats["coverage_pct"] == 100


def test_skill_visibility(tmp_path):
    body = "Base directory for this skill: /abc\nUse the first word."
    act = dict(type="tool_use", name="Skill", id="abc", input=dict(skill="abc"))
    user = dict(
        role="user",
        content=[
            dict(type="tool_result", tool_use_id="abc", content="received"),
            dict(type="text", text=body),
        ],
    )
    trace = dict(
        capture="messages-v1",
        qa_id="q",
        initial=dict(messages=[dict(role="user", content="what?")]),
        turns=[
            dict(action=dict(role="assistant", content=[act]), response=dict(messages=[user])),
            dict(action=dict(content="ok")),
        ],
    )
    batch.save(tmp_path / "t", trace)
    batch.save(
        tmp_path / "r",
        dict(record=dict(position=0, kind="qa", reward=1, qa_id="q", cli=dict(result="ok"))),
    )
    q, events, _ = side(
        dict(source_position=0, kind="qa", target_id="q"),
        dict(round=20, reward=1, result="r", trace="t"),
        tmp_path,
        None,
    )
    assert q == "what?" and events[1]["origin"] == "skill" and events[1]["visible_steps"] == [2]


def test_retry_only(tmp_path, monkeypatch):
    import sys
    from hashlib import sha256

    repo = tmp_path / "streamicl"
    (repo / "results").mkdir(parents=True)
    items = []
    for key in ["new", "done", "failed"]:
        path = repo / (key + ".json")
        batch.save(path, dict(id=key))
        digest = sha256(path.read_bytes()).hexdigest()
        items.append(dict(id=key, digest=digest, kind="qa", direction="gain", review=None))
        if key != "new":
            state = (
                dict(error="CLI timeout")
                if key == "failed"
                else dict(verdict=dict(label="insufficient"))
            )
            batch.save(repo / "results" / path.name, dict(digest=digest, seconds=1, **state))
    batch.save(repo / "panel.json", dict(items=items, counts=dict(qa=dict(FS=3))))
    calls = []

    def run(item, args):
        calls.append(item["id"])
        return dict(seconds=1, verdict=dict(label="insufficient"))

    monkeypatch.setattr(batch, "run", run)
    monkeypatch.setattr(sys, "argv", ["judge_v8", "run", "--out", str(tmp_path), "--retry-only"])
    monkeypatch.setitem(
        sys.modules, "fcntl", SimpleNamespace(flock=lambda *args: None, LOCK_EX=2, LOCK_NB=4)
    )
    batch.main()
    batch.main()
    assert calls == ["failed"]
    assert batch.read(next((repo / "results").glob("failed.*.retry")))["error"] == "CLI timeout"
