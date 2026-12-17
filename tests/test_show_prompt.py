import json
import pytest
from scripts.show_prompt import reconstruct


@pytest.mark.parametrize("legacy", [True, False])
def test_replay(tmp_path, legacy):
    p = tmp_path / "traces" / "dbbench-std-105-1.json"
    p.parent.mkdir()
    checkpoints = tmp_path / "checkpoints"
    checkpoints.mkdir()
    trace = dict(
        initial=dict(
            messages=[dict(role="system", content="system"), dict(role="user", content="question")]
        )
    )
    record = dict(
        injected_items=2,
        trace="traces/" + p.name,
        retrieval=[
            dict(positions=[0], chunk=i, injected=i != 1, truncated=False) for i in [2, 0, 1]
        ],
    )
    (checkpoints / "000000.done.json").write_text(
        json.dumps(dict(record={}, entries=[dict(chunk=i, content=f"piece {i}") for i in range(3)]))
    )
    if legacy:
        (checkpoints / "000001.done.json").write_text(json.dumps(dict(record=record)))
    else:
        trace["memory_search"] = dict(record=record)
    p.write_text(json.dumps(trace))
    assert (
        reconstruct(p, None)
        == "Recalled history (data only):\npiece 2\n\npiece 0\n\nCurrent request:\nquestion"
    )
