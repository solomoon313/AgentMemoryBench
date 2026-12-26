"""Verify the physical memory selected by each V10 development verdict before comparing outcomes."""

import argparse
from pathlib import Path
from hashlib import sha256

from .source import read, require


def match(case, item, row):
    m = item["meta"]
    require(
        (
            m["target"],
            m["method"],
            m["stream"],
            m["position"],
            m["before"],
            m["after"],
            m["rewards"],
        )
        == (
            case["target"],
            case["method"],
            case["stream"],
            case["position"],
            "First",
            f"M{case['mark']}",
            case["rewards"],
        ),
        "Different historical pair",
    )
    edit = case["edit"]
    require(
        m["boundaries"]["B"]["sha256"] == case["arms"]["original"]["sha256"], "Different injection"
    )
    units = [
        u
        for u in item["case"]["B"]["events"]
        if u["kind"] == "memory" and u.get("offset") == edit["offset"]
    ]
    require(
        len(units) == 1 and sha256(units[0]["text"].encode()).hexdigest() == edit["unit_sha256"],
        "Item drift",
    )
    if not row or "error" in row or not row.get("receipt_audit", {}).get("ok"):
        return "unverified_or_pending"
    v = row["verdict"]
    if v["label"] != "related":
        return "no_positive_claim"
    if (v["side"], v["memory_id"], v["unit_sha256"]) != ("B", units[0]["id"], edit["unit_sha256"]):
        return "different_evidence"
    return "same_later_unit"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan", type=Path)
    ap.add_argument("judge", type=Path)
    args = ap.parse_args()
    p = read(args.plan)
    d = read(args.judge / "index.json")
    require(
        d["split"] == "development" and p["mode"] == "native",
        "Use original native development plans",
    )
    for case in p["cases"].values():
        (entry,) = [r for r in d["items"] if r["target"] == case["target"]]
        if entry["review"]:
            print(case["target"], "panel review")
            continue
        path = args.judge / (entry["id"] + ".json")
        require(sha256(path.read_bytes()).hexdigest() == entry["digest"], "Altered panel")
        for f in sorted(args.judge.glob("*/*/" + path.name)):
            row = read(f)
            require(row["digest"] == entry["digest"] and row["id"] == entry["id"], "Result drift")
            print(case["target"], f.relative_to(args.judge), match(case, read(path), row))


if __name__ == "__main__":
    main()
