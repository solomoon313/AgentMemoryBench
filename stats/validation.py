"""Create private independent packets and reconcile adjudicated holdout records."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .agreement import load
from .blind import prepare
from .reliability import score

LABEL = dict(
    supported="related", independent="unrelated", uncertain="insufficient", invalid="insufficient"
)


def read(path):
    return json.loads(path.read_bytes())


def packets(folder, index):
    cases = []
    for e in index["items"]:
        if e["review"]:
            continue
        raw = (folder / (e["id"] + ".json")).read_bytes()
        if sha256(raw).hexdigest() != e["digest"]:
            raise ValueError("Case drift")
        obj = json.loads(raw)
        for s, v in zip("AB", obj["meta"]["rewards"], strict=True):
            obj["case"][s]["reward"] = v
        cases.append(dict(id=e["id"], case=obj["case"]))
    if not cases:
        raise ValueError("No verified cases")
    for rater, seed in [("reviewer1", 1207), ("reviewer2", 4218), ("adjudicator", 8181)]:
        prepare(cases.copy(), folder / rater, seed)


def reconcile(folder, index, sample, variant):
    people = [load(folder / name) for name in ["reviewer1", "reviewer2", "adjudicator"]]
    ids = {e["id"] for e in index["items"] if not e["review"]}
    if any(set(p) != ids for p in people):
        raise ValueError("Annotation frame mismatch")
    frame = {r["id"]: r for r in sample["selected"]}
    if set(frame) != {e["id"] for e in index["items"]}:
        raise ValueError("Different sample")
    reviews = []
    review_ids = set()
    forced_gaps = 0
    for e in index["items"]:
        cid = e["id"]
        if frame[cid]["digest"] != e["v8_digest"]:
            raise ValueError("Selection mismatch")
        if e["review"]:
            review_ids.add(cid)
            continue
        r1, r2, final = (p[cid] for p in people)
        if "invalid" in (r1[0], r2[0], final[0]):
            raise ValueError(f"Resolve invalid source before scoring: {cid}")
        if r1 == r2 and final != r1:
            raise ValueError("Adjudicator conflicts with consensus")
        result = read(folder / variant / "base" / (cid + ".json"))
        if result["digest"] != e["digest"]:
            raise ValueError("Wrong Judge result")
        v = result.get("verdict", {}) if result.get("receipt_audit", {}).get("ok") else {}
        if v.get("evidence_status") == "forced_gap":
            forced_gaps += 1
        reviews.append(
            dict(
                id=cid,
                r1=LABEL[r1[0]],
                r2=LABEL[r2[0]],
                reference=LABEL[final[0]],
                reference_side=final[1],
                prediction=v.get("label", "error"),
                prediction_side=v.get("side"),
            )
        )
    # No invented human labels for excluded materials. Estimate performance on
    # the verified subpopulation and report the removed probability mass.
    records = reviews
    selected = [r for r in frame.values() if r["id"] not in review_ids]
    n = sum(r["weight"] for r in selected)
    if not n:
        raise ValueError("No scoreable pairs")
    result = score(dict(sample, selected=selected, eligible=n), records)
    if review_ids:
        for metric in result["metrics"].values():
            metric["linearized_se"] = None
    result.update(
        held_for_evidence=len(review_ids),
        forced_gap_abstentions=forced_gaps,
        estimated_verified_mass=n / sample["eligible"],
        scope="verified sample only",
        uncertainty_note="If evidence exclusions split a stratum, uncertainty conditional on retained cases is descriptive.",
    )
    return result


def main():
    import os

    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["packets", "score"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--sample", type=Path)
    ap.add_argument("--variant", choices=["anchor", "frozen", "direct", "reviewed"], default="direct")
    args = ap.parse_args()
    index = read(args.folder / "index.json")
    if index["split"] != "holdout":
        ap.error("Holdout only")
    if args.action == "packets":
        packets(args.folder, index)
    else:
        if not args.sample:
            ap.error("--sample required")
        print(json.dumps(reconcile(args.folder, index, read(args.sample), args.variant), indent=2))


if __name__ == "__main__":
    main()
