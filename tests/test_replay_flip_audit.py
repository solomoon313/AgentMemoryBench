import json
import sys
import pytest
from scripts import replay_flip_audit as audit


def case():
    return dict(
        method="mem0",
        stream="balanced-5/seed-1/locomo-2",
        kind="execution",
        source_position=2,
        segment=80,
        target_id="webshop-std/111",
        online=dict(checkpoint="first.json", reward=2 / 3, trace="first-trace.json"),
        replay=[
            dict(round=m, snapshot=m, reward=r, result=f"{m}.json", trace=f"{m}-trace.json")
            for m, r in [(80, 1), (100, 0)]
        ],
    )


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def test_audit(tmp_path):
    c = case()
    src = tmp_path / "online"
    root = tmp_path / "mem0"
    for folder, v, price in [
        (src, c["online"], 90),
        (root, c["replay"][0], 70),
        (root, c["replay"][1], 70),
    ]:
        base = folder / c["stream"]
        request = f"price lower than {price} dollars"
        prompt = audit.PREFIX + "memo" + audit.SEP + request
        dump(
            base / v.get("result", "first.json"),
            dict(record=dict(position=2, reward=v["reward"], injected_chars=4)),
        )
        dump(
            base / v["trace"],
            dict(
                capture="messages-v1",
                task="webshop-std",
                index=111,
                worker=dict(request=request),
                initial=dict(messages=[dict(content=prompt)]),
                turns=[dict(action=dict(content=[dict(type="tool_use", name="click")]))],
            ),
        )
    rows = list(audit.transitions(root, src, c, False))
    assert [x["before"] for x in rows] == ["First", "M80"]
    stats = audit.stats(rows)
    assert stats["FS"] == stats["SF"] == stats["partial_flips"] == stats["price_changes"] == 1
    assert stats["flip_targets"] == 1 and stats["candidates"] == 2
    assert stats["helpful_den"] == stats["harmful_den"] == 1
    assert stats["related_den"] == 2
    c["replay"][0]["trace"] = None
    missing = audit.stats(list(audit.transitions(root, src, c, False)))
    assert missing["review"] == missing["flips"] == 2
    assert audit.stats(list(audit.transitions(root, src, c, True)))["unchecked"] == 2


def test_qa(tmp_path):
    c = dict(case(), kind="qa", target_id="q")
    v = c["online"]
    dump(tmp_path / v["checkpoint"], dict(record=dict(position=2, reward=v["reward"])))
    trace = dict(
        capture="messages-v1",
        qa_id="q",
        initial=dict(messages=[dict(content=[dict(text="question")])]),
        turns=[dict(action=dict(content="answer"))],
    )
    dump(tmp_path / v["trace"], trace)
    assert audit.inspect_side(tmp_path, v, c) == ("ok", "question", 0)
    trace["turns"][0]["capture_error"] = "ReadError"
    dump(tmp_path / v["trace"], trace)
    assert audit.inspect_side(tmp_path, v, c)[0] == "capture_gap"


def test_full_panel(tmp_path, monkeypatch):
    root = tmp_path / "b012/stage2/streamicl"
    dump(
        root / "summary.json",
        dict(mode="replay", panel="full", streams=sorted(audit.STREAMS), source_runs=str(tmp_path)),
    )
    cases = []
    for s in sorted(audit.STREAMS):
        n = 97 if s.endswith("-2") else 102
        for i in range(2 * n):
            mark = next(20 * k for k in range(1, 6) if (2 * n * k + 4) // 5 > i)
            # Alternate pair ordering at segment boundaries to match 1794 QA comparisons.
            qa = i % 2 == 0
            if "seed-3" not in s or (s.endswith("locomo-2") and i < 50):
                qa = not qa
            cases.append(
                dict(
                    stream=s,
                    method="streamicl",
                    source_position=i,
                    kind="qa" if qa else "execution",
                    target_id=f"q{i}" if qa else f"os-std/{i}",
                    segment=mark,
                    online=dict(reward=0),
                    replay=[dict(round=m, snapshot=m, reward=1) for m in range(mark, 101, 20)],
                )
            )
    path = root / "cases.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in cases))
    out = tmp_path.parent / (tmp_path.name + "-reports")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit",
            "--quick",
            "--root",
            str(tmp_path),
            "--out",
            str(out),
            "--methods",
            "streamicl",
            "mem0",
        ],
    )
    audit.main()
    assert audit.read(out / "budget.json")["flips"] == 1194
    assert "mem0" in (out / "skipped.csv").read_text()
    with path.open("a") as f:
        f.write(json.dumps(cases[0]) + "\n")
    with pytest.raises(ValueError, match="repeated"):
        audit.panel(root)
