"""E8 sampling and read-only panel metrics. No agent, storage or service calls."""

import random
from collections import Counter
from statistics import mean, stdev, variance

from ..snapshots import boundaries

MARKS = (20, 40, 60, 80, 100)


def sample(spec, per_kind):
    """Use only the source plan. Balance execution domains when available."""
    events = spec["events"]
    rng = random.Random(f"e8:{spec['task']}:{spec['history']}:{spec['seed']}")
    selections = []
    start = 0
    counts = Counter()
    for mark, (_, end) in boundaries(events).items():
        for kind in ("qa", "execution"):
            pool = [i for i in range(start, end) if events[i]["kind"] == kind]
            if len(pool) < per_kind:
                raise ValueError(f"Not enough {kind} targets at {mark}")
            rng.shuffle(pool)
            used = set()
            for _ in range(per_kind):
                if kind == "qa":
                    i = pool.pop()
                else:
                    i = min(
                        pool, key=lambda p: (events[p]["task"] in used, counts[events[p]["task"]])
                    )
                    pool.remove(i)
                    used.add(events[i]["task"])
                    counts[events[i]["task"]] += 1
                selections.append((int(mark), i, kind))
        start = end
    return sorted(selections)


def metrics(rows, selections):
    """Each row is indexed by (snapshot percent, original zero-based event position)."""
    out = {}
    for kind in ("qa", "execution"):
        matrix = {}
        for j in MARKS:
            ids = [p for t, p, k in selections if t == j and k == kind]
            matrix[j] = {i: mean(rows[i, p] for p in ids) for i in MARKS if i >= j}
        out[kind] = dict(
            matrix=matrix,
            replay_sr=mean(r[100] for r in matrix.values()),
            bwt=mean(r[100] - r[j] for j, r in matrix.items() if j < 100),
            forgetting=mean(max(r.values()) - r[100] for j, r in matrix.items() if j < 100),
        )
    return out


def aggregate(results):
    """Average histories within each seed, then estimate between-seed variance."""
    report = {}
    for kind in ("qa", "execution"):
        report[kind] = {}
        for key in ("replay_sr", "bwt", "forgetting"):
            groups = {}
            for seed, result in results:
                groups.setdefault(seed, []).append(result[kind][key])
            values = {s: mean(g) for s, g in groups.items()}
            v = list(values.values())
            report[kind][key] = dict(
                by_seed=values,
                mean=mean(v),
                sd=stdev(v) if len(v) > 1 else None,
                variance=variance(v) if len(v) > 1 else None,
            )
    return report
