"""Verify E8 points in a finished stream or suite. --backfill creates missing points."""

import argparse
import csv
import json
from pathlib import Path

from agentmemorybench.snapshots import Snapshots


def process(run, backfill):
    series = Snapshots(run)
    total = json.loads((run / "cost.json").read_bytes())["events"]
    if total != series.total:
        raise ValueError(f"Not a complete run: {run}")
    for i in range(total):
        path = run / "checkpoints" / f"{i:06d}.done.json"
        item = json.loads(path.read_bytes())
        if item["record"]["position"] != i:
            raise ValueError(f"Wrong event position in {path}")
        series.record(item, verify=not backfill)
    if set(series.data["points"]) != set(series.ends):
        raise ValueError(f"Inconsistent snapshot list at {run}")
    return len(series.ends)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path", type=Path, help="Suite containing summary.csv, or one run containing cost.json"
    )
    parser.add_argument("--backfill", action="store_true", help="Write missing E8 artifacts only")
    args = parser.parse_args()
    root = args.path
    if (root / "summary.csv").is_file():
        with (root / "summary.csv").open(encoding="utf8") as f:
            runs = [
                root / "runs" / r["stream"] for r in csv.DictReader(f) if r["status"] == "complete"
            ]
    else:
        runs = [root]
    if not runs:
        parser.error("No completed streams")
    count = 0
    for run in runs:
        count += process(run, args.backfill)
        print(f"OK {run}", flush=True)
    print(f"{len(runs)} complete streams, {count} snapshot points")


if __name__ == "__main__":
    main()
