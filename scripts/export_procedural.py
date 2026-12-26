"""Export private procedural evidence. The packaged entry point uses the standard library only."""

import argparse
from collections import Counter
from datetime import datetime
import os
from pathlib import Path
from scripts.export_db_os import METHODS, export
from scripts.replay_flip_audit import panel

DOMAINS = {
    "db": "dbbench-std",
    "os": "os-std",
    "kg": "kg-std",
    "alfworld": "alfworld-std",
    "webshop": "webshop-std",
}


def replay(base):
    envs = {name: env for env, name in DOMAINS.items()}
    for method in ("none", *METHODS):
        group = (
            "b012"
            if method in ("none", "streamicl", "chunk-rag")
            else "baselines"
            if method == "recent-context"
            else "memory-Qwen3.5-9B"
        )
        root = base / "replay/fixed" / group / "stage2" / method
        if not (root / "summary.json").is_file() or not (root / "cases.jsonl").is_file():
            print("NO FULL REPLAY", method, flush=True)
            continue
        try:
            _, cases = panel(root)
        except (KeyError, ValueError) as e:
            print("REVIEW REPLAY", method, type(e).__name__, flush=True)
            continue
        counts = Counter()
        for case in cases:
            if case["kind"] != "execution":
                continue
            tid = case["target_id"]
            env = envs[tid.split("/")[0]]
            before = "First"
            x = case["online"]["reward"]
            for item in case["replay"]:
                y = item["reward"]
                after = f"M{item['round']}"
                state = ("S" if x == 1 else "F") + ("S" if y == 1 else "F")
                counts[state] += 1
                yield dict(
                    batch="replay",
                    env=env,
                    method=method,
                    stream=case["stream"],
                    position=case["source_position"],
                    target_id=tid,
                    before=before,
                    after=after,
                    rewards=[x, y],
                    state=state,
                )
                before, x = after, y
        print("REPLAY", method, dict(counts), flush=True)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base", type=Path, default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b")
    )
    args = p.parse_args()
    out = Path.cwd() / datetime.now().strftime("AMB-Procedural-%Y%m%d-%H%M%S-%f.jsonl.gz")
    export(args.base, out, True, tasks=DOMAINS, replay=replay)


if __name__ == "__main__":
    main()
