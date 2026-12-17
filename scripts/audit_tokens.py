"""Read-only agent token audit for historical batches. CSV goes to stdout."""

import argparse
import csv
import json
import sys
from pathlib import Path

from agentmemorybench.evaluation.efficiency import agent_usage, token_coverage


def audit_stream(run):
    targets = []
    with (run / "events.jsonl").open(encoding="utf8") as events:
        for line in events:
            row = json.loads(line)
            if row["kind"] == "session":
                continue
            tokens = row["cost"].get("agent_tokens")
            if tokens is None:
                path = run / row["trace"] if row.get("trace") else None
                counts, source = agent_usage(row.get("cli") or {}, path)
                if source != "incomplete":
                    tokens = sum(counts.values())
            targets.append(dict(kind=row["kind"], cost=dict(agent_tokens=tokens)))
    return dict(targets=len(targets), **token_coverage(targets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    root = parser.parse_args().suite
    writer = csv.DictWriter(
        sys.stdout,
        lineterminator="\n",
        fieldnames=[
            "stream",
            "targets",
            "known_agent_tokens",
            "agent_tokens_covered",
            "agent_token_coverage",
        ],
    )
    writer.writeheader()
    with (root / "summary.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["status"] == "complete":
                data = audit_stream(root / "runs" / row["stream"])
                if data["targets"] != int(row["qa"]) + int(row["execution"]):
                    raise ValueError(f"Inconsistent target count for {row['stream']}")
                writer.writerow(dict(stream=row["stream"], **data))


if __name__ == "__main__":
    main()
