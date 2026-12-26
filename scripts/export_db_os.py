"""Private DB/OS development export. Only committed events and saved probes, no model calls."""

import argparse
import gzip
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

TASKS = {"db": "dbbench-std", "os": "os-std"}
MASK = re.compile(
    r"(?i)(?:bearer\s+|(?:api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*[\"']?)[^\s\"',;}]+|sk-[A-Za-z0-9_-]{16,}|-----BEGIN [^-]*PRIVATE KEY-----.*?-----END [^-]*PRIVATE KEY-----",
    re.S,
)


def read(p):
    return json.loads(p.read_bytes())


def episode(folder, rec):
    path = (folder / rec["trace"]).resolve()
    if not path.is_relative_to(folder.resolve()):
        raise ValueError("Trace outside run")
    raw = path.read_bytes()
    t = json.loads(raw)
    if t.get("reward") != rec["reward"]:
        raise ValueError("Trace reward disagrees with record")
    w = t.get("worker", t)
    if "worker" in t:
        request = w["request"]
    else:
        initial = t["initial"]
        request = initial["messages"][-1]["content"][initial.get("request_start", 0) :]
    steps = []
    for turn in w["turns"]:
        if turn.get("source") == "skill":
            continue
        calls = turn["action"].get("tool_calls") or []
        response = turn.get("response")
        messages = (response or {}).get("messages", [])
        ids = {c["id"] for c in calls}
        steps.append(
            dict(
                calls=[{k: c["function"][k] for k in ("name", "arguments")} for c in calls],
                observations=[
                    m["content"]
                    for m in messages
                    if m.get("role") == "tool"
                    and m.get("tool_call_id") in ids
                    and not response.get("finish")
                ],
                missing_response=response is None,
                finish=(response or {}).get("finish"),
                status=(response or {}).get("status"),
            )
        )
    return dict(
        request=request,
        steps=steps,
        trace_sha256=hashlib.sha256(raw).hexdigest(),
        cli_error=bool((t.get("cli") or {}).get("is_error") or t.get("error")),
    )


METHODS = (
    "streamicl",
    "chunk-rag",
    "recent-context",
    "awm",
    "xskill",
    "ace",
    "reme",
    "mem0",
    "everos",
)


def stage2(suite, method, tasks=TASKS):
    for seed in (1, 2, 3):
        for history in (2, 6):
            slug = f"balanced-5/seed-{seed}/locomo-{history}"
            folder = suite / slug
            if method != "none" and not (folder / "events.jsonl").is_file():
                continue
            if read(folder / "manifest.json")["memory"] != method:
                raise ValueError(f"Method mismatch at {folder}")
            for line in (folder / "events.jsonl").read_bytes().splitlines():
                r = json.loads(line)
                if r["kind"] != "execution" or r["task"] not in tasks.values():
                    continue
                env = next(k for k, v in tasks.items() if v == r["task"])
                yield (
                    "stage2",
                    env,
                    folder,
                    r,
                    r.get("cost", {}),
                    dict(
                        stream=slug,
                        position=r["position"],
                        target_id=f"{r['task']}/{r['index']}",
                        method=method,
                    ),
                )


def collect(base, all_methods=False, tasks=TASKS, include_multi=False):
    online = base / "online/fixed"
    yield from stage2(online / "b012/stage2/runs", "none", tasks)
    methods = METHODS if all_methods else ("streamicl",)
    if all_methods:
        for method in methods:
            if method in ("streamicl", "chunk-rag"):
                src = online / "b012"
            elif method == "recent-context":
                src = online / "baselines/recent-context"
            else:
                src = (
                    online / "memory-Qwen3.5-9B" / ("xskill-v12" if method == "xskill" else method)
                )
            yield from stage2(src / "stage2/runs" / method, method, tasks)
    for env in tasks:
        old = base / "transfer" / ("e9-os-v2" if env == "os" else "e9") / "runs"
        new = base / "transfer/dev-1226/runs/calibrate-once"
        for batch, method, root in [
            ("e9", "none", old),
            *(("e9", method, old) for method in methods),
            *([("dev-multi", "none", new.parent)] if include_multi else []),
            ("dev", "none", new),
        ]:
            run = root / method / env
            if not (run / "plan.json").exists():
                print("NO PLAN", batch, method, env)
                continue
            plan = read(run / "plan.json")
            for j in plan["jobs"]:
                folder = run / j["stream"] / f"{j['mark']:03d}"
                path = folder / (j["target_id"] + ".json")
                if not path.exists():
                    continue
                r = read(path)
                if (
                    any(r[k] != v for k, v in j.items())
                    or r["method"] != method
                    or r["environment"] != env
                    or r["record"]["reward"] != r["reward"]
                ):
                    raise ValueError(f"Wrong result: {path}")
                yield (
                    batch,
                    env,
                    folder,
                    r["record"],
                    r["cost"],
                    dict(j, method=method, source_ids=r["source_ids"], panel_sha256=plan["data"]),
                )


def scrub(x):
    if isinstance(x, str):
        return MASK.sub("[REDACTED]", x)
    if isinstance(x, list):
        return [scrub(v) for v in x]
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
    return x


def export(base, out, all_methods=False, *, tasks=TASKS, replay=None):
    counts = Counter()
    warnings = Counter()
    seen = set()
    tmp = out.with_suffix(".partial")
    with gzip.open(tmp, "xt", encoding="utf8") as f:
        for batch, env, folder, rec, cost, meta in collect(
            base, all_methods, tasks, include_multi=replay is not None
        ):
            group = f"{batch}/{meta['method']}/{env}"
            key = (group, meta["stream"], meta["target_id"], meta.get("mark"), meta.get("position"))
            if key in seen:
                raise ValueError("Duplicate trial")
            seen.add(key)
            data = dict(
                meta,
                batch=batch,
                env=env,
                reward=rec["reward"],
                status=rec.get("status"),
                actions=rec.get("actions"),
                elapsed_s=rec.get("elapsed_s"),
                output_tokens=cost.get("agent_output_tokens"),
                agent_tokens=cost.get("agent_tokens"),
            )
            if meta["method"] == "none":
                if rec.get("injected_tokens") or rec.get("injected_chars"):
                    raise ValueError("Unexpected No Memory injection")
                try:
                    data.update(episode(folder, rec))
                except (FileNotFoundError, KeyError, ValueError) as exc:
                    data["trace_review"] = type(exc).__name__
                    warnings[group] += 1
            else:
                data.update(
                    read_positions=rec.get("read_positions"),
                    injected_tokens=rec.get("injected_tokens"),
                )
            counts[group] += 1
            f.write(json.dumps(scrub(data), ensure_ascii=False) + "\n")
            if len(seen) % 100 == 0:
                print("Read", len(seen), flush=True)
        extra = 0
        if replay:
            for row in replay(base):
                f.write(json.dumps(row) + "\n")
                extra += 1
    with gzip.open(tmp, "rt", encoding="utf8") as f:
        if sum(1 for line in f if json.loads(line)) != len(seen) + extra:
            raise ValueError("Incomplete archive")
    tmp.rename(out)
    stage_counts = dict(db=120, os=120, kg=119, webshop=120, alfworld=118)
    e9_counts = dict(db=351, os=257, kg=198, webshop=350, alfworld=360)
    calibration = dict(db=24, os=27, alfworld=8)
    for group in sorted(counts):
        batch, _, env = group.split("/")
        expected = {"stage2": stage_counts, "e9": e9_counts, "dev": calibration}.get(batch, {}).get(
            env, "-"
        )
        print(group, counts[group], "/", expected, "trace_review", warnings[group])
    if replay:
        print("Replay adjacent pairs", extra)
    print(
        "Archive",
        out,
        "rows",
        len(seen) + extra,
        "sha256",
        hashlib.sha256(out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base", type=Path, default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b")
    )
    p.add_argument(
        "--all-methods",
        action="store_true",
        help="Include available Stage 2 and E9 metrics for all nine methods without memory text or traces",
    )
    args = p.parse_args()
    export(
        args.base,
        Path.cwd() / datetime.now().strftime("AMB-DB-OS-%Y%m%d-%H%M%S-%f.jsonl.gz"),
        args.all_methods,
    )
