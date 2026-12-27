from scripts.online_tables import DOM, root, scores, render
from pathlib import Path
import pytest


def test_means():
    c = {}
    for seed in (1, 2, 3):
        for h in (2, 6):
            for i, task in enumerate(DOM.values()):
                c["stage2", "none", "balanced-5", seed, h, task] = [
                    (j, 1 if i == 0 else 0.5) for j in range(i + 1)
                ]
                c["stage1", "none", task, seed, h, "qa"] = [("id", int(h == 2))]
            c["single", "oracle", "locomo", seed, h, "qa"] = [("id", int(seed == 1))]
    a = scores(c)
    r = {(x["suite"], x["metric"]): x for x in a}
    assert r["stage2", "execution"]["macro"] == 20
    assert r["stage2", "execution"]["pooled"] == pytest.approx(100 / 15)
    assert r["stage2", "webshop_raw"]["macro"] == 50
    assert r["stage1", "qa"]["macro"] == 50
    assert r["single", "qa"]["sd"] == pytest.approx(57.735, abs=0.001)
    assert "N/A" in render(a)
    del c["stage1", "none", "kg", 1, 2, "qa"]
    assert not any(x["suite"] == "stage1" for x in scores(c))


def test_roots():
    assert str(root(Path("."), "xskill", "stage2").as_posix()).endswith(
        "xskill-v12/stage2/runs/xskill"
    )
    assert root(Path("."), "none", "single").as_posix() == "baselines/none/single/runs"
    assert root(Path("."), "none", "stage2").as_posix() == "b012/stage2/runs"


def test_qa_order_and_incomplete_pair():
    from scripts.online_tables import paired

    c = {}
    for i in (1, 2, 3):
        for h in (2, 6):
            c["single", "none", "locomo", i, h, "qa"] = [("q", 0)]
            c["stage1", "none", "db", i, h, "qa"] = [("q", 1)]
    assert next(paired(c))["stage1_minus_single_pp"] == 100
    c["stage1", "none", "db", 1, 2, "qa"] = [("other", 1)]
    r = next(paired(c))
    assert r["matched"] == 5 and r["stage1_minus_single_pp"] is None
