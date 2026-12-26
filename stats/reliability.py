"""Draw a private V8 holdout and evaluate blind reviews. Standard library only."""

import argparse
import csv
from collections import defaultdict, Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import variance

V9_DEV = {
    "05a4aef6886b38bb0ce8",
    "8a5a2f8004c4b2f16b75",
    "d51fa1569f0936f304f6",
    "1f96ca32e5156b49de71",
}
INTERVENTION = {"conv-41#q0066", "alfworld/82", "alfworld-std/82"}
LABELS = {"related", "unrelated", "insufficient"}


def development(v7, v8, v9, audit, extra):
    """Read frozen development records. V8 has no smoke flag, so exclude every saved attempt."""
    targets = set(INTERVENTION)
    for panel in v7:
        items = [json.loads(line) for line in panel.read_bytes().splitlines() if line.strip()]
        if not items:
            raise ValueError(f"Empty V7 panel: {panel}")
        targets.update(r["meta"]["target"] for r in items)
    for index in v9:
        entries = json.loads(index.read_bytes())
        if not V9_DEV <= entries.keys():
            raise ValueError(f"Incomplete V9 development index: {index}")
        targets.update(r["target"] for r in entries.values())
    for root in v8:
        files = sorted(root.glob("*/results/*.json"))
        if not files:
            raise ValueError(f"No V8 smoke results under {root}")
        targets.update(json.loads(path.read_bytes())["meta"]["target"] for path in files)
    with audit.open(encoding="utf-8-sig", newline="") as f:
        held = list(csv.DictReader(f))
    if len(held) != 17 or len({r["id"] for r in held}) != 17:
        raise ValueError("Expected the 17 distinct V8 review cases in audit.csv")
    targets.update(r["target"] for r in held)
    for file in extra:
        names = json.loads(file.read_bytes())
        if not isinstance(names, list):
            raise ValueError("Expected a JSON array of additional targets")
        targets.update(names)
    if not all(isinstance(t, str) and t.strip() for t in targets):
        raise ValueError("Missing development target")
    return sorted(targets)


def sample(root, dev, seed, per):
    if (
        per < 2
        or not isinstance(dev, list)
        or not dev
        or not all(isinstance(x, str) and x for x in dev)
    ):
        raise ValueError("Supply a nonempty target exclusion list and per-stratum n >= 2")
    excluded = set(dev) | INTERVENTION
    events = {}
    for path in sorted(root.glob("*/panel.json")):
        panel = json.loads(path.read_bytes())
        for e in panel["items"]:
            key = e["id"]
            raw = (path.parent / (key + ".json")).read_bytes()
            if key in events or sha256(raw).hexdigest() != e["digest"]:
                raise ValueError(f"Duplicate id or changed evidence {key}")
            item = json.loads(raw)
            m = item["meta"]
            if key in V9_DEV or key == "fb793d377fbb72ea":
                excluded.add(m["target"])
            events[key] = dict(
                id=key,
                method=m["method"],
                target=m["target"],
                kind=m["kind"],
                direction=m["direction"],
                digest=e["digest"],
                review=bool(e["review"]),
            )
    if not events:
        raise ValueError("Empty panel")
    strata = defaultdict(list)
    for row in events.values():
        if row["target"] in excluded:
            continue
        h = (row["method"], row["kind"], row["direction"], row["review"])
        strata[h].append(row)
    rng = Random(seed)
    rows = []
    for h, pop in sorted(strata.items()):
        n = len(pop) if h[-1] else min(per, len(pop))
        for row in rng.sample(sorted(pop, key=lambda r: r["id"]), n):
            rows.append(dict(row, N=len(pop), n=n, weight=len(pop) / n))
    if not rows:
        raise ValueError("No eligible holdout")
    rng.shuffle(rows)
    return dict(
        seed=seed,
        per=per,
        frame=len(events),
        eligible=sum(map(len, strata.values())),
        excluded_targets=sorted(excluded),
        selected=rows,
    )


def score(panel, reviews):
    rows = panel["selected"]
    by_id = {a["id"]: a for a in reviews}
    if len(reviews) != len(by_id) or set(by_id) != {r["id"] for r in rows}:
        raise ValueError("Require one review per sampled event")
    cells, human, strata = Counter(), Counter(), defaultdict(list)
    for r in rows:
        a = by_id[r["id"]]
        ref, pred = a["reference"], a["prediction"]
        if (
            not {a["r1"], a["r2"], ref} <= LABELS
            or pred not in LABELS | {"error", "review"}
            or (a["r1"] == a["r2"] and ref != a["r1"])
            or (r["review"] and pred != "review")
        ):
            raise ValueError(f"Invalid coding {r['id']}")
        for role in ("reference", "prediction"):
            if a[role] == "related" and a.get(role + "_side") not in {"A", "B", "both"}:
                raise ValueError(f"Missing or invalid {role}_side for {r['id']}")
        human[a["r1"], a["r2"]] += r["weight"]
        cells[ref, pred] += r["weight"]
        strata[r["method"], r["kind"], r["direction"], r["review"]].append((r, a))
    total = panel["eligible"]
    agree = sum(human[t, t] for t in LABELS) / total
    chance = (
        sum(sum(human[t, u] for u in LABELS) * sum(human[v, t] for v in LABELS) for t in LABELS)
        / total**2
    )
    out = {}

    def same_side(a):
        return a["reference_side"] == a["prediction_side"]

    for name, denom, hit in [
        ("accepted", lambda t, p: True, lambda a: a["prediction"] in LABELS),
        (
            "decided",
            lambda t, p: True,
            lambda a: a["prediction"] in {"related", "unrelated"},
        ),
        (
            "label_three_way",
            lambda t, p: True,
            lambda a: a["reference"] == a["prediction"],
        ),
        (
            "strict_three_way",
            lambda t, p: True,
            lambda a: a["reference"] == a["prediction"]
            and (a["reference"] != "related" or same_side(a)),
        ),
        ("same_side_given_both_related", lambda t, p: t == p == "related", same_side),
        (
            "precision_resolved",
            lambda t, p: p == "related" and t != "insufficient",
            lambda a: a["reference"] == "related",
        ),
        (
            "unsupported_or_unresolved",
            lambda t, p: p == "related",
            lambda a: a["reference"] != "related",
        ),
        ("recall", lambda t, p: t == "related", lambda a: a["prediction"] == "related"),
        (
            "false_positive_rate",
            lambda t, p: t == "unrelated",
            lambda a: a["prediction"] == "related",
        ),
        (
            "overclaim_on_insufficient",
            lambda t, p: t == "insufficient",
            lambda a: a["prediction"] == "related",
        ),
    ]:
        included = {a["id"] for a in reviews if denom(a["reference"], a["prediction"])}
        y = sum(r["weight"] for r in rows if r["id"] in included)
        x = sum(r["weight"] for r in rows if r["id"] in included and hit(by_id[r["id"]]))
        support = len(included)
        entry = out[name] = dict(
            raw_denominator=support,
            weighted_denominator=y,
            weighted_numerator=x,
            estimate=x / y if y else None,
            linearized_se=None,
        )
        if 0 < x < y and all(
            len(g) == g[0][0]["n"] and (len(g) > 1 or len(g) == g[0][0]["N"])
            for g in strata.values()
        ):
            var = 0
            for group in strata.values():
                N, n = group[0][0]["N"], len(group)
                if N > n:
                    z = [(hit(a) - x / y) if r["id"] in included else 0 for r, a in group]
                    var += N * (N - n) * variance(z) / n
            entry["linearized_se"] = math.sqrt(var) / y
    return dict(
        n=len(rows),
        eligible=total,
        human_agreement=agree,
        human_kappa=(agree - chance) / (1 - chance) if chance < 1 else None,
        weighted_reference_by_prediction={f"{t}/{p}": v for (t, p), v in sorted(cells.items())},
        metrics=out,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    dev = sub.add_parser("dev-targets")
    for key in ("v7-panel", "v8-smoke", "v9-index"):
        dev.add_argument("--" + key, type=Path, action="append", required=True)
    dev.add_argument("--audit", type=Path, required=True)
    dev.add_argument("--extra", type=Path, action="append", default=[])
    draw = sub.add_parser("draw")
    draw.add_argument("root", type=Path)
    draw.add_argument("excluded_targets", type=Path)
    draw.add_argument("--seed", default=1226, type=int)
    draw.add_argument("--per", default=10, type=int)
    evaluate = sub.add_parser("score")
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("reviews", type=Path)
    args = ap.parse_args()
    if args.action == "dev-targets":
        result = development(args.v7_panel, args.v8_smoke, args.v9_index, args.audit, args.extra)
    elif args.action == "draw":
        result = sample(
            args.root,
            json.loads(args.excluded_targets.read_bytes()),
            args.seed,
            args.per,
        )
    else:
        result = score(
            json.loads(args.manifest.read_bytes()),
            [json.loads(line) for line in args.reviews.read_bytes().splitlines()],
        )
    print(json.dumps(result, indent=2))
