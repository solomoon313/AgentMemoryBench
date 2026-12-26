import csv
from hashlib import sha256
import json
from stats.validation import packets, reconcile


def test_held_not_label_and_undo_swap(tmp_path):
    item = dict(
        id="random",
        meta=dict(method="hidden", rewards=[0.75, 1]),
        case=dict(task="Choose", A=dict(events=[], gaps=[]), B=dict(events=[], gaps=[])),
    )
    raw = json.dumps(item).encode()
    (tmp_path / "random.json").write_bytes(raw)
    digest = sha256(raw).hexdigest()
    index = dict(
        items=[
            dict(id="random", review=None, v8_digest="old", digest=digest),
            dict(id="hold", review="no evidence", v8_digest="other"),
        ]
    )
    packets(tmp_path, index)
    for name in ["reviewer1", "reviewer2", "adjudicator"]:
        folder = tmp_path / name
        assert "hidden" not in (folder / "stage1/item0001.json").read_text()
        mapping = json.loads((folder / "PRIVATE.json").read_text())[0]["displayed_to_original"]
        with (folder / "stage3/form.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["token", "label", "side"])
            w.writerow(["item0001", "supported", next(k for k, v in mapping.items() if v == "A")])
    path = tmp_path / "direct/base"
    path.mkdir(parents=True)
    (path / "random.json").write_text(
        json.dumps(
            dict(
                digest=digest, receipt_audit=dict(ok=True), verdict=dict(label="related", side="B")
            )
        )
    )
    sample = dict(
        eligible=2,
        selected=[
            dict(
                id="random",
                method="m",
                kind="qa",
                direction="gain",
                review=False,
                digest="old",
                n=1,
                N=1,
                weight=1,
            ),
            dict(id="hold", digest="other", review=True, weight=1),
        ],
    )
    r = reconcile(tmp_path, index, sample, "direct")
    assert r["estimated_verified_mass"] == 0.5
    assert r["metrics"]["strict_three_way"]["estimate"] == 0
    assert r["metrics"]["label_three_way"]["estimate"] == 1
