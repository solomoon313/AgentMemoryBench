import json
import pytest
from scripts.recover_first import recover
from tokenizers import Tokenizer, models, pre_tokenizers


@pytest.mark.parametrize("kind", ["qa", "execution"])
@pytest.mark.parametrize(
    "budget,text", [(1, "first "), (2, "first item"), (4, "first item\n\nsecond item")]
)
def test_legacy(tmp_path, kind, budget, text):
    enc = Tokenizer(models.WordLevel({"unk": 0}, unk_token="unk"))
    enc.pre_tokenizer = pre_tokenizers.Whitespace()
    cp = tmp_path / "checkpoints"
    cp.mkdir()
    entries = [
        dict(position=0, chunk=i, content=v) for i, v in enumerate(["second item", "first item"])
    ]
    (cp / "000000.done.json").write_text(json.dumps(dict(record=dict(position=0), entries=entries)))
    hits = [
        dict(
            positions=[0],
            chunk=i,
            score=i,
            injected=i == 1 or budget == 4,
            truncated=i == 1 and budget == 1,
        )
        for i in [1, 0]
    ]
    count = 2 if budget == 4 else 1
    rec = dict(
        kind=kind,
        position=1,
        reward=1,
        read_positions=[0] * count,
        retrieval=hits,
        retrieved_items=2,
        retrieved_tokens=4,
        injected_items=count,
        injected_tokens=budget,
        truncated=budget < 4,
        truncated_tokens=4 - budget,
        qa_id="q",
        cli=dict(result="x"),
        task="kg-std",
        index=2,
    )

    def write():
        (tmp_path / "done").write_text(
            json.dumps(
                dict(
                    record=rec,
                    entries=[],
                    score=dict(qa_id="q", predicted_answer="x", answer="secret"),
                )
            )
        )

    write()
    trace = dict(
        task="kg-std",
        index=2,
        reward=1,
        memory_search=dict(record=rec),
        initial=dict(messages=[dict(content="test")]),
        turns=[dict(action={"x": 1}, response={"y": 1})],
    )
    (tmp_path / "trace").write_text(json.dumps(trace))
    c = dict(
        kind=kind,
        target_id="q" if kind == "qa" else "kg-std/2",
        source_position=1,
        online=dict(checkpoint="done", trace="trace", reward=1),
    )
    spec = dict(events=[{}, dict(rec, question="test")], retrieval=dict(memory_tokens=budget))
    result = recover(c, spec, tmp_path, {}, enc)
    assert result["memory"] == text and "secret" not in json.dumps(result)
    if kind == "qa":
        assert result["answer_check"] == "exact"
        rec["cli"]["result"] = "\n  x\t\r\n"
        write()
        recovered = recover(c, spec, tmp_path, {}, enc)
        assert recovered["answer_check"] == "outer_whitespace"
        assert recovered["answer"] == rec["cli"]["result"]
        rec["cli"]["result"] = "Final answer: x"
        write()
        with pytest.raises(ValueError, match="answer mismatch"):
            recover(c, spec, tmp_path, {}, enc)
        rec["cli"].update(result="x", is_error=True)
        write()
        with pytest.raises(ValueError, match="CLI error"):
            recover(c, spec, tmp_path, {}, enc)
        rec["cli"]["is_error"] = False
    rec["injected_tokens"] += 1
    write()
    with pytest.raises(ValueError, match="mismatch"):
        recover(c, spec, tmp_path, {}, enc)
