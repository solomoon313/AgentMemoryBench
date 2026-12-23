"""E8 sampling and read-only panel metrics. No agent, storage or service calls."""

import random
from collections import Counter, defaultdict
from statistics import mean, quantiles, stdev, variance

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
            if per_kind is None:
                selections.extend((int(mark), i, kind) for i in pool)
                continue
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
        sizes = {}
        for j in MARKS:
            ids = [p for t, p, k in selections if t == j and k == kind]
            if not ids:
                raise ValueError(f"No {kind} probes in segment {j}")
            sizes[j] = len(ids)
            matrix[j] = {i: mean(rows[i, p] for p in ids) for i in MARKS if i >= j}
        out[kind] = dict(
            matrix=matrix,
            bwt_by_gap={
                gap: mean(matrix[j][j + 20 * gap] - matrix[j][j] for j in MARKS[:-gap])
                for gap in range(1, len(MARKS))
            },
            segment_sizes=sizes,
            replay_sr=mean(rows[100, p] for _, p, k in selections if k == kind),
            bwt=mean(r[100] - r[j] for j, r in matrix.items() if j < 100),
            forgetting=mean(max(r.values()) - r[100] for j, r in matrix.items() if j < 100),
        )
    return out


def aggregate(results):
    """Average histories within each seed, then estimate between-seed variance."""

    def summarize(pairs):
        groups = defaultdict(list)
        for seed, value in pairs:
            groups[seed].append(value)
        values = {s: mean(g) for s, g in groups.items()}
        v = list(values.values())
        return dict(
            by_seed=values,
            mean=mean(v),
            sd=stdev(v) if len(v) > 1 else None,
            variance=variance(v) if len(v) > 1 else None,
        )

    report = {}
    for kind in ("qa", "execution"):
        report[kind] = {
            key: summarize((seed, r[kind][key]) for seed, r in results)
            for key in ("replay_sr", "bwt", "forgetting")
        }
        report[kind]["bwt_by_gap"] = {
            d: summarize((seed, r[kind]["bwt_by_gap"][d]) for seed, r in results)
            for d in range(1, len(MARKS))
        }
    return report


BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 42


def paired_gains(cases, *, draws=BOOTSTRAP_DRAWS):
    """Paired percentile intervals conditional on observed histories, clustering repeated IDs."""
    groups = defaultdict(list)
    for case in cases:
        groups[case["kind"]].append(case)
        if case["kind"] == "execution":
            groups[case["task"]].append(case)
    report = {}
    for key, group in groups.items():
        # Preserve equal seed/stream weights; each ID moves as a unit across seeds.
        sizes = Counter(c["stream"] for c in group)
        seeds = Counter({c["stream"]: c["seed"] for c in group}.values())
        clusters = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        for c in group:
            w = 1 / (sizes[c["stream"]] * seeds[c["seed"]])
            v = clusters[c["target_id"]]
            v[0] += w
            v[1] += w * c["online"]["reward"]
            v[2] += w * c["replay"][0]["reward"]
            v[3] += w * c["replay"][-1]["reward"]
        blocks = list(clusters.values())

        def rates(sample):
            weight, a, b, c = map(sum, zip(*sample))
            return a / weight, b / weight, c / weight

        a, b, c = rates(blocks)
        stats = dict(
            n=len(group), unique_targets=len(blocks), streams=len(sizes), online=a, first=b, final=c
        )
        rng = random.Random(BOOTSTRAP_SEED)
        boot = (
            [rates(rng.choices(blocks, k=len(blocks))) for _ in range(draws)]
            if len(blocks) > 1
            else []
        )
        for name, i, j in (("early_gain", 0, 1), ("later_gain", 1, 2), ("overall_gain", 0, 2)):
            values = (a, b, c)
            interval = None
            if boot:
                q = quantiles([row[j] - row[i] for row in boot], n=40, method="inclusive")
                interval = [q[0], q[-1]]
            stats[name] = dict(delta=values[j] - values[i], ci95=interval)
        report[key] = stats
    return report
