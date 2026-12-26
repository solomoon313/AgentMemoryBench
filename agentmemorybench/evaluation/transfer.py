"""E9 frozen source binding and descriptive, seed-level transfer statistics."""

from collections import defaultdict
from statistics import mean, variance
from ..snapshots import boundaries

MARKS = (20, 40, 60, 80, 100)


def bind(spec, targets):
    """One target per eligible snapshot. Never inspect a source reward."""
    events = spec["events"]
    ends = boundaries(events)
    seen = {}
    for pos, event in enumerate(events):
        if event["kind"] == "session":
            continue
        key = event["qa_id"] if event["kind"] == "qa" else f"{event['task']}/{event['index']}"
        seen[key] = pos
    jobs = []
    for row in targets:
        if row["environment"] == "locomo" and row["initial"]["history"] != spec["history"]:
            continue
        ids = row["source_ids"]
        if not 1 <= len(ids) <= 3 or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid sources: {row['target_id']}")
        if not all(i in seen for i in ids):
            continue
        positions = [seen[i] for i in ids]
        for mark, (_, end) in ends.items():
            if max(positions) < end:
                jobs.append(dict(target_id=row["target_id"], sources=positions, mark=int(mark)))
    return sorted(jobs, key=lambda j: (j["mark"], j["target_id"]))


def summarize(records):
    """Equal histories within seed, equal seeds. Compare only matched probes."""
    cells = defaultdict(dict)
    for r in records:
        key = (r["seed"], r["history"], r["target_id"])
        for domain in {r["environment"], r["kind"]}:
            cells[domain, r["mark"]][key] = r["reward"]

    def stats(pairs):
        streams = defaultdict(list)
        for (seed, h, _), x in pairs.items():
            streams[seed, h].append(x)
        seeds = defaultdict(list)
        for (seed, h), v in streams.items():
            seeds[seed].append(mean(v))
        values = {str(s): mean(v) for s, v in sorted(seeds.items())}
        return dict(
            n=len(pairs),
            streams=len(streams),
            by_seed=values,
            mean=mean(values.values()) if values else None,
            variance=variance(values.values()) if len(values) > 1 else None,
        )

    result = {}
    for domain in sorted({k for k, m in cells}):
        series = {}
        changes = {}
        for i, m in enumerate(MARKS):
            now = cells[domain, m]
            series[m] = dict(
                success=stats({k: int(v == 1) for k, v in now.items()}), reward=stats(now)
            )
            for earlier in MARKS[:i]:
                old = cells[domain, earlier]
                changes[f"{earlier}-{m}"] = stats(
                    {
                        k: int(now[k] == 1) - int(old[k] == 1)
                        for k in sorted(now.keys() & old.keys())
                    }
                )
        result[domain] = dict(snapshots=series, paired_success_change=changes)
    return result
