"""Read only online evaluation outputs. Export scores and IDs, never prompts or responses."""

import argparse
import csv
import io
import json
import os
import zipfile
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from collections import defaultdict, Counter

DOM = {
    "dbbench-std": "db",
    "os-std": "os",
    "kg-std": "kg",
    "alfworld-std": "alfworld",
    "webshop-std": "webshop",
}
METHODS = "none streamicl chunk-rag recent-context mem0 everos awm xskill ace reme oracle".split()
SUITES = ["single", "stage1", "stage2"]


def root(base, m, s):
    if m == "oracle":
        return base / "oracle-qa-v1" / s
    if m in ("none", "chunk-rag", "streamicl", "recent-context"):
        b = base / "baselines" / m if s == "single" or m == "recent-context" else base / "b012"
    else:
        b = base / "memory-Qwen3.5-9B" / ("xskill-v12" if m == "xskill" else m)
    d = b / s / "runs"
    return d if m == "none" else d / m


def read(p):
    return json.loads(p.read_bytes())


def collect(base):
    cells = {}
    issues = []
    for s in SUITES:
        for m in METHODS:
            d = root(base, m, s)
            tasks = ["balanced-5"] if s == "stage2" else list(DOM.values())
            if s == "single":
                tasks = ["locomo"] if m == "oracle" else tasks + ["locomo"]
            print(s, m, flush=True)
            for t in tasks:
                for seed in (1, 2, 3):
                    for h in (2, 6):
                        slug = f"{t}/seed-{seed}/locomo-{h}"
                        folder = d / slug
                        n = 97 if h == 2 else 102
                        try:
                            if m == "oracle":
                                rows = []
                                for p in sorted(folder.glob("[0-9]" * 6 + ".json")):
                                    x = read(p)
                                    if (x["stream"], x["position"], x["method"], x["reward"]) != (
                                        slug,
                                        int(p.stem),
                                        m,
                                        x["record"]["reward"],
                                    ):
                                        raise ValueError("Oracle mismatch")
                                    rows.append(x["record"])
                            else:
                                if read(folder / "manifest.json")["memory"] != m:
                                    raise ValueError("method mismatch")
                                rows = [
                                    json.loads(line)
                                    for line in (folder / "events.jsonl").read_bytes().splitlines()
                                    if line.strip()
                                ]
                            parts = defaultdict(list)
                            for r in rows:
                                k = r["kind"]
                                if k == "session":
                                    continue
                                if k == "qa":
                                    domain, tid = "qa", r["qa_id"]
                                elif k == "execution":
                                    domain, tid = DOM[r["task"]], str(r["index"])
                                else:
                                    raise ValueError("unknown kind")
                                if (
                                    type(r["reward"]) not in (int, float)
                                    or not 0 <= r["reward"] <= 1
                                ):
                                    raise ValueError("invalid reward")
                                parts[domain].append((tid, r["reward"]))
                            expected = (
                                ["qa"]
                                if m == "oracle" or t == "locomo"
                                else ([t] if s == "single" else ["qa", t])
                            )
                            if s == "stage2" and m != "oracle":
                                expected = ["qa", *DOM.values()]
                            if set(parts) != set(expected) or any(
                                len(set(i for i, v in a)) != len(a) for a in parts.values()
                            ):
                                raise ValueError("domain or duplicate ID")
                            if "qa" in parts and len(parts["qa"]) != n:
                                raise ValueError("QA incomplete")
                            if len(expected) > 1 or "qa" not in expected:
                                if sum(len(a) for k, a in parts.items() if k != "qa") != n:
                                    raise ValueError("execution incomplete")
                                if s == "stage2" and any(
                                    len(parts[e]) not in (n // 5, n // 5 + 1) for e in DOM.values()
                                ):
                                    raise ValueError("domain allocation")
                            for k, a in parts.items():
                                ref = cells.get((s, "none", t, seed, h, k))
                                if m != "none" and ref and [i for i, _ in ref] != [i for i, _ in a]:
                                    raise ValueError("target order differs from none")
                            for k, a in parts.items():
                                cells[s, m, t, seed, h, k] = a
                        except (OSError, ValueError, KeyError, TypeError) as err:
                            issues.append(
                                dict(suite=s, method=m, stream=slug, issue=str(err)[:140])
                            )
    return cells, issues


def scores(cells):
    output = []
    for s in SUITES:
        for m in METHODS:
            for kind in ["qa", "execution", *DOM.values(), "webshop_raw"]:
                if m == "oracle" and kind != "qa":
                    continue
                domains = list(DOM.values()) if kind == "execution" else [kind.removesuffix("_raw")]
                tasks = list(DOM.values()) if s == "stage1" and kind == "qa" else None
                values = []
                raw = []
                for seed in (1, 2, 3):
                    units = []
                    for h in (2, 6):
                        for domain in domains:
                            for task in tasks or (
                                ["balanced-5"]
                                if s == "stage2"
                                else ["locomo" if domain == "qa" else domain]
                            ):
                                records = cells.get((s, m, task, seed, h, domain), [])
                                if records:
                                    v = [
                                        r if kind.endswith("_raw") else int(r == 1)
                                        for _, r in records
                                    ]
                                    raw.extend(v)
                                    units.append(mean(v))
                    if len(units) == 2 * len(domains) * len(tasks or [1]):
                        values.append(100 * mean(units))
                if len(values) == 3:
                    output.append(
                        dict(
                            suite=s,
                            method=m,
                            metric=kind,
                            macro=mean(values),
                            sd=stdev(values),
                            n=len(raw),
                            hits=sum(raw) if kind != "webshop_raw" else "",
                            pooled=100 * mean(raw),
                            seed1=values[0],
                            seed2=values[1],
                            seed3=values[2],
                        )
                    )
    return output


def render(s):
    lookup = {(r["suite"], r["method"], r["metric"]): r for r in s}
    lines = [
        "Method           Single QA    Single Exec  Stage1 QA    Stage1 Exec  Stage2 QA    Stage2 Exec"
    ]
    for m in METHODS:
        line = f"{m:16}"
        for suite in SUITES:
            for kind in ("qa", "execution"):
                r = lookup.get((suite, m, kind))
                value = (
                    f"{r['macro']:.2f}±{r['sd']:.2f}"
                    if r
                    else ("N/A" if m == "oracle" and kind != "qa" else "--")
                )
                line += f"{value:<13}"
        lines.append(line.rstrip())
    return "\n".join(lines)


def paired(cells):
    for m in METHODS:
        for t in DOM.values():
            for k in ["qa"] if m == "oracle" else ["qa", t]:
                by_seed = []
                flips = Counter()
                for i in (1, 2, 3):
                    histories = []
                    for h in (2, 6):
                        old = cells.get(("single", m, "locomo" if k == "qa" else t, i, h, k))
                        new = cells.get(("stage1", m, t, i, h, k))
                        if not old or not new or [x[0] for x in old] != [x[0] for x in new]:
                            continue
                        changes = [(a == 1, b == 1) for (_, a), (_, b) in zip(old, new)]
                        flips.update(changes)
                        histories.append(mean(b - a for a, b in changes) * 100)
                    if len(histories) == 2:
                        by_seed.append(mean(histories))
                yield dict(
                    method=m,
                    task=t,
                    metric=k,
                    matched=sum(flips.values()),
                    fs=flips[False, True],
                    sf=flips[True, False],
                    stage1_minus_single_pp=mean(by_seed) if len(by_seed) == 3 else None,
                    sd=stdev(by_seed) if len(by_seed) == 3 else None,
                )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/online/fixed"),
    )
    a = p.parse_args()
    cells, issues = collect(a.base)
    table = scores(cells)
    output = Path.cwd() / datetime.now().strftime("AMB-Online-%Y%m%d-%H%M%S-%f.zip")
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED) as z:

        def save(name, rows):
            if not rows:
                return
            f = io.StringIO()
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
            z.writestr(name, f.getvalue().encode("utf-8-sig"))

        save("metrics.csv", table)
        save("single_stage1_pairs.csv", list(paired(cells)))
        save(
            "streams.csv",
            [
                dict(
                    suite=s,
                    method=m,
                    task=t,
                    seed=i,
                    history=h,
                    metric=k,
                    n=len(a),
                    hits=sum(v == 1 for _, v in a),
                    strict_pct=100 * mean(v == 1 for _, v in a),
                )
                for (s, m, t, i, h, k), a in cells.items()
            ],
        )
        save("issues.csv", issues)
        save(
            "trials.csv",
            [
                dict(
                    suite=s,
                    method=m,
                    task=t,
                    seed=i,
                    history=h,
                    domain=k,
                    ordinal=j,
                    target_id=tid,
                    reward=r,
                )
                for (s, m, t, i, h, k), a in cells.items()
                for j, (tid, r) in enumerate(a)
            ],
        )
        fail = Counter(
            (h, tid)
            for (s, m, t, i, h, k), a in cells.items()
            if m == "oracle"
            for tid, r in a
            if r != 1
        )
        save(
            "oracle_failures.csv",
            [dict(history=h, qa_id=tid, failures=n) for (h, tid), n in fail.most_common()],
        )
        z.writestr("table.txt", render(table))
    print(render(table))
    print("Stream issues", len(issues), Counter((r["suite"], r["method"]) for r in issues))
    print("Saved", output)


if __name__ == "__main__":
    main()
