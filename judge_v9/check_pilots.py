"""Private, read-only crosswalk of V7/V8 development examples. No inference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from scripts.replay_flip_audit import panel, read
from judge_v8.evidence import pair
from .verified import upgrade


def crosswalk(root, v8, first, method, stream, position):
    src, cases = panel(root)
    (case,) = (
        c for c in cases if (c["stream"], c["source_position"]) == (stream, position)
    )
    before, after = case["online"], case["replay"][0]
    current = pair(case, before, after, src, root, first, recheck=True)
    folder = v8 / method
    cid = current["id"]
    (entry,) = (x for x in read(folder / "panel.json")["items"] if x["id"] == cid)
    raw = (folder / f"{cid}.json").read_bytes()
    if sha256(raw).hexdigest() != entry["digest"]:
        raise ValueError("V8 digest mismatch")
    frozen = json.loads(raw)
    upgraded = upgrade(frozen, case, src, root, first)
    return upgraded, case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/replay/fixed"),
    )
    parser.add_argument("--v8", type=Path, default=Path("/mnt/workspace/amb-judge-v8"))
    parser.add_argument(
        "--first", type=Path, required=True, help="Directory containing first.jsonl"
    )
    parser.add_argument("--v7", type=Path, required=True, help="V7 input panel JSONL")
    args = parser.parse_args()
    first = {
        (x["method"], x["stream"], x["position"]): x
        for x in map(json.loads, (args.first / "first.jsonl").read_bytes().splitlines())
    }
    alf, _ = crosswalk(
        args.root / "b012/stage2/streamicl",
        args.v8,
        first,
        "streamicl",
        "balanced-5/seed-2/locomo-2",
        100,
    )
    b = alf["meta"]["boundaries"]["B"]
    unit = next(e for e in alf["case"]["B"]["events"] if e["kind"] == "memory")
    if (alf["id"], b["items"], b["chars"], len(unit["text"])) != (
        "05a4aef6886b38bb0ce8",
        4,
        25357,
        4320,
    ) or "go to shelf 3" not in unit["text"].rstrip().splitlines()[-1]:
        raise ValueError("ALFWorld development evidence drift")
    print(json.dumps(dict(v8=alf["id"], boundaries=alf["meta"]["boundaries"])))
    (old,) = (
        x
        for x in map(json.loads, args.v7.read_bytes().splitlines())
        if x["id"] == "fb793d377fbb72ea"
    )
    m = old["meta"]
    if sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:16] != old["id"]:
        raise ValueError("V7 metadata digest mismatch")
    maria, case = crosswalk(
        args.root / "memory-Qwen3.5-9B/stage2/mem0",
        args.v8,
        first,
        "mem0",
        m["stream"],
        m["position"],
    )
    meta = maria["meta"]
    if any(
        m[k] != meta[k] for k in ("method", "target", "before", "after", "rewards")
    ) or any(
        not Path(path).as_posix().endswith("/" + m["stream"] + "/" + v["trace"])
        for path, v in zip(
            m["traces"], [case["online"], case["replay"][0]], strict=True
        )
    ):
        raise ValueError("V7 and V8 point to different attempts")
    (frag,) = (
        e
        for e in old["case"]["B"]["events"]
        if e["id"] == "B3" and e["kind"] == "memory"
    )
    (unit,) = (
        e
        for e in maria["case"]["B"]["events"]
        if e["kind"] == "memory"
        and e["offset"] <= frag["offset"]
        and e["text"].startswith(frag["text"], frag["offset"] - e["offset"])
    )
    print(
        json.dumps(
            dict(
                v7=old["id"],
                v8=maria["id"],
                boundaries=meta["boundaries"],
                rank=unit["rank"],
                sha256=sha256(unit["text"].encode()).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    main()
