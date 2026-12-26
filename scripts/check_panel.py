"""Compare the frozen KG and WebShop panels with DSW native evidence."""
import json
import os
from pathlib import Path
from scripts.transfer import load_targets, adapter_hashes
from agentmemorybench.snapshots import digest

data = Path("data/transfer")
root = Path(os.getenv("E9_BASE", "/mnt/data/AgentMemoryBench/outputs/qwen38-27b")) / "transfer/e9/verified"
rows = load_targets(data / "targets.jsonl")
accepted = set(json.loads((data / "accepted.json").read_bytes()))
for env in ("kg", "webshop"):
    folder = root / env
    stamp = json.loads((folder / "inputs.json").read_bytes())
    if stamp != dict(targets=digest(data / "targets.jsonl"), adapter=adapter_hashes(data, env), image=None):
        raise ValueError(f"Check {env} verification version or image override")
    actual = set()
    for k, row in rows.items():
        if row["environment"] != env:
            continue
        results = []
        for seed in ([1, 2, 3] if env == "webshop" else [1]):
            v = json.loads((folder / f"{k}-{seed}.json").read_bytes())
            if (v["target_id"], v["seed"]) != (k, seed):
                raise ValueError(k)
            results.append(v["passed"])
            if env == "webshop" and not v["passed"]:
                print(k, seed, v.get("reason") or v.get("error") or "inspect full record")
        if all(results):
            actual.add(k)
    expected = {k for k in accepted if rows[k]["environment"] == env}
    if expected != actual:
        raise ValueError(f"{env} mismatched IDs: {sorted(expected ^ actual)}")
    print(env, len(actual), "PASS")
