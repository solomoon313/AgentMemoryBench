import pytest
from scripts.factual_controls import variants, schedule


def case():
    msgs = {
        k: dict(dia_id=k, date="July 1", speaker="Pat", text=t)
        for k, t in [("D1:1", "I walk twice weekly."), ("D2:1", "My cat sleeps.")]
    }
    t = dict(reference=dict(evidence=[msgs["D1:1"]], answer="4 visits"))
    spec = dict(old="twice", new="three times", answer="6 visits", donors=["D2:1"])
    return t, spec, msgs


def test_edit():
    t, s, m = case()
    v = variants(t, s, m)
    assert v["counterfactual"]["evidence"][0]["text"] == "I walk three times weekly."
    assert (
        v["gold"] == t["reference"] and v["gold"]["evidence"][0]["text"] == "I walk twice weekly."
    )
    assert v["distractor"]["answer"] == "4 visits" and v["counterfactual"]["answer"] == "6 visits"


@pytest.mark.parametrize("bad", [dict(old="never"), dict(answer="4 visits"), dict(donors=["D1:1"])])
def test_reject(bad):
    t, s, m = case()
    with pytest.raises(ValueError):
        variants(t, {**s, **bad}, m)


def test_order():
    items = {str(k): ["gold"] if k < 40 else [] for k in range(166)}
    jobs = schedule(items)
    assert len(jobs) == len(set(map(tuple, jobs))) == 246
    assert sum(a == "distractor" for _, a in jobs) == 166
    assert len(set(k for k, _ in jobs[:6])) == 2
    assert (
        sum(
            jobs.index([str(k), "gold"]) < jobs.index([str(k), "counterfactual"]) for k in range(40)
        )
        == 20
    )
