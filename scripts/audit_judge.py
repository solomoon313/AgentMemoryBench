"""Regrade matched B012 predictions using the online LoCoMo-Refined judge."""

import argparse
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.service_config import load_services


def sample(stage, count, seed):
    runs = stage / "runs"
    groups = {name: {} for name in ("none", "streamicl", "chunk-rag")}
    for path in sorted(runs.rglob("scored.jsonl")):
        parts = path.parent.relative_to(runs).parts
        name = parts[0] if parts[0] in ("streamicl", "chunk-rag") else "none"
        slug = "/".join(parts if name == "none" else parts[1:])
        for line in path.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            key = (slug, row["qa_id"])
            if key in groups[name] or row["llm_score"] not in (0, 1) or row.get("errors"):
                raise ValueError(f"Invalid score or duplicate in {path}: {key}")
            groups[name][key] = row
    keys = groups["none"].keys()
    if not keys or any(group.keys() != keys for group in groups.values()):
        raise ValueError(f"Missing or unmatched B012 records in {stage}")
    chosen = random.Random(seed).sample(sorted(keys), count)
    for name, group in groups.items():
        for key in chosen:
            row = group[key]
            ref = groups["none"][key]
            if (row["question"], row["answer"]) != (ref["question"], ref["answer"]):
                raise ValueError(f"Question mismatch for {key}")
            yield name, key[0], row


def metrics(rows):
    n = len(rows)
    up = sum(r["old"] < r["new"] for r in rows)
    down = sum(r["old"] > r["new"] for r in rows)
    old = sum(r["old"] for r in rows)
    new = sum(r["new"] for r in rows)
    expected = old * (n - new) + new * (n - old)
    llm = [r for r in rows if r["calls"]]
    return dict(
        n=n,
        agreement=1 - (up + down) / n,
        kappa=1 - n * (up + down) / expected if expected else None,
        wrong_to_correct=up,
        correct_to_wrong=down,
        delta_pp=100 * (up - down) / n,
        old_accuracy=old / n,
        new_accuracy=new / n,
        llm_n=len(llm),
        llm_agreement=sum(r["old"] == r["new"] for r in llm) / len(llm) if llm else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="B012 directory containing stage1 and stage2")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--services", type=Path, default=Path("configs/services.toml"))
    parser.add_argument("--count", default=100, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    config = load_services(args.services)
    if config["judge"]["provider"] != "vllm" or args.count < 1:
        parser.error("Expected a local vLLM judge and a positive sample count")
    os.environ["AMB_SERVICES_JSON"] = json.dumps(config)
    from agentmemorybench.evaluation.locomo import online_judge

    records = []
    for stage in ("stage1", "stage2"):
        print(f"Reading {stage}", flush=True)
        records.extend((stage, *r) for r in sample(args.root / stage, args.count, args.seed))

    args.output.mkdir(parents=True, exist_ok=False)
    summary = {}
    with (
        TemporaryDirectory() as tmp,
        (args.output / "labels.jsonl").open("w", encoding="utf8") as out,
    ):
        # QA IDs recur across streams. Use an audit-only lookup key for each prediction.
        refs = Path(tmp) / "questions.jsonl"
        with refs.open("w", encoding="utf8") as f:
            for i, (_, _, _, row) in enumerate(records):
                print(
                    json.dumps(dict(qa_id=str(i), question=row["question"], answer=row["answer"])),
                    file=f,
                )
        with online_judge(refs) as grade:
            for i, (stage, method, slug, row) in enumerate(records):
                usage = {}
                result = grade(
                    dict(qa_id=str(i), predicted_answer=row["predicted_answer"]), usage=usage
                )
                if result.get("errors") or result["llm_score"] not in (0, 1):
                    raise ValueError(f"Invalid grade at {stage}/{method}/{slug} {row['qa_id']}")
                item = dict(
                    stage=stage,
                    method=method,
                    stream=slug,
                    qa_id=row["qa_id"],
                    old=int(row["llm_score"]),
                    new=int(result["llm_score"]),
                    calls=usage["judge_calls"],
                )
                print(json.dumps(item), file=out, flush=True)
                summary.setdefault(f"{stage}/{method}", []).append(item)
                if (i + 1) % 25 == 0:
                    print(f"{i + 1}/{len(records)}", flush=True)
    report = dict(
        seed=args.seed,
        judge=config["judge"]["model"],
        groups={name: metrics(rows) for name, rows in summary.items()},
    )
    text = json.dumps(report, indent=2)
    (args.output / "summary.json").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
