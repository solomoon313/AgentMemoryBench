"""Export paired M100 development evidence, including unchanged outcomes. Standard library only."""

import argparse
from collections import Counter
from datetime import datetime
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path

from judge_v8.evidence import side, texts
from scripts.export_db_os import episode, read, scrub
from scripts.replay_flip_audit import PREFIX, SEP

GROUPS = {"dba": 12, "dbb": 12, "dbc": 12, "osa": 12, "osb": 12, "osc": 12, "alfa": 8, "alfb": 4}
METHODS = ("none", "streamicl", "awm", "xskill")


def injected(r, t):
    rec = r["record"]
    n = rec.get("injected_chars") or 0
    k = rec.get("injected_items") or 0
    prompt = texts(t["initial"]["messages"][0])[-1]
    if not n:
        if k or prompt.startswith(PREFIX):
            raise ValueError("Unexpected memory")
        return []
    if not prompt.startswith(PREFIX) or not prompt.startswith(SEP, len(PREFIX) + n):
        raise ValueError("Bad prompt boundary")
    payload = prompt[len(PREFIX) : len(PREFIX) + n]
    units = []
    for i, u in enumerate(r["candidates"][:k]):
        text = u["content"]
        if k == 1 and len(text) > n:
            if not text.startswith(payload):
                raise ValueError("Partial item mismatch")
            text = payload
        units.append(
            dict(
                rank=i + 1,
                text=text,
                partial=len(text) != len(u["content"]),
                positions=u["source_positions"],
            )
        )
    if len(units) != k or "\n\n".join(u["text"] for u in units) != payload:
        raise ValueError("Native items disagree")
    return units


def extract(path, j, method, env):
    r = read(path)
    rec = r["record"]
    if (
        any(r[k] != v for k, v in j.items())
        or r["method"] != method
        or r["environment"] != env
        or rec["reward"] != r["reward"]
        or rec["written"]
        or str(rec["index"]) != j["target_id"]
    ):
        raise ValueError(f"Trial identity: {path.name}")
    result = dict(
        reward=r["reward"],
        source_ids=r["source_ids"],
        actions=rec.get("actions"),
        status=rec.get("status"),
        output_tokens=r["cost"].get("agent_output_tokens"),
        agent_tokens=r["cost"].get("agent_tokens"),
        injected_tokens=rec.get("injected_tokens"),
        read_positions=rec.get("read_positions"),
    )
    try:
        result.update(episode(path.parent, rec))
        t = read(path.parent / rec["trace"])
        result["units"] = injected(r, t)
        c = dict(
            source_position=rec["position"],
            kind="execution",
            method=method,
            target_id=f"{rec['task']}/{rec['index']}",
        )
        v = dict(result=path.name, round=100, trace=rec["trace"], reward=rec["reward"])
        question, events, flags = side(c, v, path.parent, None, recheck=True)
        if question != result["request"]:
            raise ValueError("Task mismatch")
        result.update(
            flags=flags,
            visible_steps=next(
                (e["visible_steps"] for e in events if e.get("origin") == "injection"), []
            ),
            evidence=[
                e
                for e in events
                if e.get("origin") != "injection"
                and e["kind"] in ("memory", "action", "observation", "answer")
            ],
        )
    except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
        result["review"] = type(exc).__name__ + (
            ": " + str(exc)[:90] if isinstance(exc, (KeyError, ValueError)) else ""
        )
    return result


def collect(base, groups=GROUPS):
    for group, n in groups.items():
        env = "alfworld" if group.startswith("alf") else group[:2]
        paths = {
            m: base
            / ("dev-1227" if m == "none" else "match-1227")
            / group
            / "runs/calibrate-once"
            / m
            / env
            for m in METHODS
        }
        plan = read(paths["none"] / "plan.json")
        fingerprint = sha256((paths["none"] / "plan.json").read_bytes()).hexdigest()
        if (
            plan["method"] != "none"
            or len({j["target_id"] for j in plan["jobs"]}) != n
            or len(plan["jobs"]) != n
            or any(j["mark"] != 100 for j in plan["jobs"])
        ):
            raise ValueError(f"Wrong panel: {group}")
        for m, d in paths.items():
            p = read(d / "plan.json")
            if (
                p["method"] != m
                or (m != "none" and p["baseline_sha256"] != fingerprint)
                or any(
                    p[k] != plan[k]
                    for k in (
                        "jobs",
                        "calibration",
                        "model",
                        "judge",
                        "data",
                        "sources",
                        "images",
                        "adapters",
                    )
                )
            ):
                raise ValueError(f"Plan mismatch: {group}/{m}")
        for j in plan["jobs"]:
            rows = {
                m: extract(d / j["stream"] / "100" / (j["target_id"] + ".json"), j, m, env)
                for m, d in paths.items()
            }
            if len({tuple(v["source_ids"]) for v in rows.values()}) != 1:
                raise ValueError("Changed source IDs")
            yield dict(
                j,
                group=group,
                environment=env,
                baseline_sha256=fingerprint,
                data=plan["data"],
                request_match=len({v.get("request") for v in rows.values()}) == 1
                and all(v.get("request") for v in rows.values()),
                runs=rows,
            )


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base", type=Path, default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/transfer")
    )
    args = p.parse_args()
    out = Path(datetime.now().strftime("AMB-Match-Evidence-%Y%m%d-%H%M%S-%f.jsonl.gz"))
    tmp = out.with_suffix(".partial")
    counts = {m: Counter() for m in METHODS[1:]}
    flags = Counter()
    with gzip.open(tmp, "xt", encoding="utf8") as f:
        for i, r in enumerate(collect(args.base), 1):
            if not r["request_match"]:
                flags["request_review"] += 1
            for m, x in r["runs"].items():
                if "review" in x:
                    flags[m + " " + x["review"]] += 1
                if m != "none":
                    counts[m][
                        "".join(
                            "S" if y == 1 else "F"
                            for y in [r["runs"]["none"]["reward"], x["reward"]]
                        )
                    ] += 1
            print(json.dumps(scrub(r), ensure_ascii=False), file=f)
            if i % 4 == 0:
                print("Read", i, "/84", flush=True)
    with gzip.open(tmp, "rt", encoding="utf8") as f:
        ids = {json.loads(line)["target_id"] for line in f}
    if len(ids) != 84:
        raise ValueError("Incomplete export")
    tmp.rename(out)
    for m, c in counts.items():
        print(m, dict(c))
    print("Evidence review", dict(flags))
    print(out.resolve(), sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
