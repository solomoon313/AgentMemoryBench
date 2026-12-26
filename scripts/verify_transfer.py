"""Run E9 native controls on DSW A. Save per-task evidence, never mutate candidate files."""

import argparse
import json
import os
import time
from pathlib import Path
from contextlib import closing
from datetime import timedelta
from agentmemorybench.environments import TASKS
from agentmemorybench.environments.transfer import Worker
from agentmemorybench.snapshots import digest
from agentmemorybench.siliconflow import redact
from scripts.transfer import load_targets, materialize, adapter_hashes
from scripts.replay import save


def check(data, out, env, rows, limit=None, retry=False):
    out = out / env
    out.mkdir(parents=True, exist_ok=True)
    inputs = {
        "targets": digest(data / "targets.jsonl"),
        "adapter": adapter_hashes(data, env),
        "image": os.getenv(f"E9_{env.upper()}_IMAGE"),
    }
    manifest = out / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != inputs:
        raise ValueError(f"Inputs changed. Choose a new verification directory for {env}")
    save(manifest, inputs)
    jobs = []
    passed = failed = 0
    for row in rows:
        if row["environment"] != env:
            continue
        for seed in [1, 2, 3] if env == "webshop" else [1]:
            path = out / f"{row['target_id']}-{seed}.json"
            if path.exists():
                v = json.loads(path.read_bytes())
                if v["passed"]:
                    passed += 1
                    continue
                if not retry:
                    failed += 1
                    continue
            jobs.append((materialize(row, seed), path))
    print(env, "previous", passed, failed, "pending", len(jobs), flush=True)
    if jobs:
        start = time.monotonic()
        with closing(Worker(env, data)) as w:
            for n, (row, path) in enumerate(jobs[:limit], 1):
                before = time.monotonic()
                result = w.request("verify", row)
                if not isinstance(result.get("passed"), bool):
                    raise ValueError(f"Invalid validation result for {path}")
                result.update(
                    target_id=row["target_id"], seed=row["seed"], seconds=time.monotonic() - before
                )
                save(path, result)
                passed += result["passed"]
                failed += not result["passed"]
                eta = timedelta(seconds=round((time.monotonic() - start) * (len(jobs) - n) / n))
                print(
                    env,
                    path.stem,
                    "PASS" if result["passed"] else "FAIL",
                    n,
                    len(jobs),
                    "ETA",
                    eta,
                    flush=True,
                )
    return dict(passed=passed, failed=failed, remaining=max(0, len(jobs) - (limit or len(jobs))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--only", choices=TASKS, nargs="+", default=list(TASKS))
    p.add_argument("--limit", type=int, help="Maximum new checks per environment")
    p.add_argument("--retry-errors", action="store_true")
    args = p.parse_args()
    if args.limit is not None and args.limit <= 0:
        p.error("Use a positive limit")
    rows = list(load_targets(args.data / "targets.jsonl").values())
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for env in args.only:
        try:
            results[env] = check(args.data, args.out, env, rows, args.limit, args.retry_errors)
        except Exception as exc:
            results[env] = {"error": redact(str(exc))[:600]}
        print(env, results[env], flush=True)
        save(args.out / "last_run.json", results)
    if any(r.get("error") or r.get("failed") for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
