"""Recover B012 First evidence from frozen retrieval provenance. Never rerank."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path

from agentmemorybench.memories.base import MemoryItem
from agentmemorybench.memories.budget import pack_memory
from scripts.replay_flip_audit import panel, read, inspect_side


def rebuild(rec, run, cache, encoder, budget):
    items = []
    for hit in rec.get("retrieval", []):
        (pos,) = hit["positions"]
        if not 0 <= pos < rec["position"]:
            raise ValueError("nonhistorical source")
        if pos not in cache:
            saved = read(run / "checkpoints" / f"{pos:06}.done.json")
            entries = saved["entries"]
            if saved["record"]["position"] != pos or any(e["position"] != pos for e in entries):
                raise ValueError("source mismatch")
            cache[pos] = {e["chunk"]: e["content"] for e in entries}
            if len(cache[pos]) != len(entries):
                raise ValueError("ambiguous source chunk")
        items.append(MemoryItem(cache[pos][hit["chunk"]], [pos], hit["score"], hit["chunk"]))
    rebuilt = {}
    text = pack_memory(items, encoder, budget, rebuilt)
    for key in (
        "read_positions",
        "retrieved_items",
        "retrieved_tokens",
        "injected_items",
        "injected_tokens",
        "truncated",
        "truncated_tokens",
        "retrieval",
    ):
        if rec.get(key) != rebuilt.get(key):
            raise ValueError("accounting mismatch: " + key)
    return text


def recover(c, spec, run, cache, encoder):
    pos = c["source_position"]
    event = spec["events"][pos]
    a = c["online"]
    saved = read(run / a["checkpoint"])
    rec = saved["record"]
    if (
        rec["position"] != pos
        or rec["kind"] != c["kind"]
        or event["kind"] != c["kind"]
        or rec["reward"] != a["reward"]
    ):
        raise ValueError("record mismatch")
    if c["kind"] == "qa":
        if not rec["qa_id"] == event["qa_id"] == saved["score"]["qa_id"] == c["target_id"]:
            raise ValueError("question mismatch")
        answer = rec["cli"]["result"]
        if rec["cli"].get("is_error"):
            raise ValueError("CLI error")
        # LoCoMo-Refined 8870911 strips the CLI string in _merge_question_predictions.
        # The separate response field can also remove answer wrappers. Do not use it here.
        predicted = saved["score"]["predicted_answer"]
        if not isinstance(answer, str) or not isinstance(predicted, str):
            raise ValueError("invalid answer type")
        if answer.strip() != predicted:
            raise ValueError("answer mismatch after evaluator strip")
        evidence = dict(
            question=event["question"],
            answer=answer,
            answer_check="exact" if answer == predicted else "outer_whitespace",
            source="checkpoint_prediction",
        )
    else:
        trace = read(run / a["trace"])
        for obj in (trace, rec, event):
            if f"{obj['task']}/{obj['index']}" != c["target_id"]:
                raise ValueError("task mismatch")
        if (
            trace["reward"] != a["reward"]
            or trace.get("error")
            or (trace.get("cli") or {}).get("is_error")
        ):
            raise ValueError("execution result mismatch")
        logged = trace["memory_search"]["record"]
        for key in ("position", "read_positions", "retrieval", "injected_tokens"):
            if logged.get(key) != rec.get(key):
                raise ValueError("trace retrieval mismatch")
        turns = trace["turns"]
        if not turns or any(not t.get("action") or not t.get("response") for t in turns):
            raise ValueError("worker gap")
        evidence = dict(
            question=trace["initial"]["messages"][-1]["content"],
            source="worker_actions",
            trace=a["trace"],
            turns=len(turns),
        )
    text = rebuild(rec, run, cache, encoder, spec["retrieval"]["memory_tokens"])
    return dict(
        **evidence,
        memory=text,
        provenance="reconstructed_ranked_prefix",
        injected_tokens=rec["injected_tokens"],
        sha256=sha256(text.encode()).hexdigest(),
    )


def main():
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/replay/fixed/b012/stage2"),
    )
    ap.add_argument(
        "--tokenizer", type=Path, default=Path("/opt/llm-serving/models/Qwen3.8-27B/tokenizer.json")
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("/mnt/workspace/amb-ops")
        / datetime.now().strftime("first-evidence-%Y%m%d-%H%M%S"),
    )
    args = ap.parse_args()
    os.umask(0o077)
    digest = sha256(args.tokenizer.read_bytes()).hexdigest()
    encoder = Tokenizer.from_file(str(args.tokenizer))
    encoder.no_padding()
    encoder.no_truncation()
    args.out.mkdir(parents=True, exist_ok=False)
    print("Private output", args.out)
    counts = Counter()
    answer_checks = Counter()
    with (args.out / "first.jsonl").open("x", encoding="utf8") as out:
        for method in ("streamicl", "chunk-rag"):
            root = args.root / method
            src, cases = panel(root)
            for slug in sorted({c["stream"] for c in cases}):
                run = src / slug
                spec = read(run / "manifest.json")
                cfg = spec["retrieval"]
                if (
                    spec["memory"] != method
                    or cfg["tokenizer_sha256"] != digest
                    or cfg["truncation_policy"] != "ranked_whole_items"
                ):
                    raise ValueError(f"Check tokenizer or protocol: {run}")
                cache = {}
                for c in cases:
                    if c["stream"] != slug:
                        continue
                    a, b = c["online"], c["replay"][0]
                    if (a["reward"] == 1) == (b["reward"] == 1):
                        continue
                    row = dict(
                        method=method,
                        stream=slug,
                        position=c["source_position"],
                        kind=c["kind"],
                        target=c["target_id"],
                        mark=b["round"],
                        rewards=[a["reward"], b["reward"]],
                    )
                    right, prompt, _ = inspect_side(root / slug, b, c)
                    row["replay_check"] = right
                    try:
                        row.update(recover(c, spec, run, cache, encoder))
                        if c["kind"] == "qa":
                            answer_checks[method, row["answer_check"]] += 1
                        row["first_check"] = "reconstructed"
                        row["request_changed"] = row["question"] != prompt if prompt else None
                    except (
                        KeyError,
                        ValueError,
                        IndexError,
                        TypeError,
                        OSError,
                        AttributeError,
                    ) as exc:
                        row["first_check"] = type(exc).__name__ + (
                            ": " + str(exc)[:90] if type(exc) in (ValueError, KeyError) else ""
                        )
                    counts[method, c["kind"], row["first_check"], right] += 1
                    print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
                print("Checked", method, slug)
    for k, n in sorted(counts.items()):
        print(*k, n)
    for k, n in sorted(answer_checks.items()):
        print("QA answer check", *k, n)
    print(
        "First flips",
        sum(counts.values()),
        "reconstructed",
        sum(n for k, n in counts.items() if k[2] == "reconstructed"),
    )


if __name__ == "__main__":
    main()
