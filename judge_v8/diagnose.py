"""Read-only V8 review diagnostics. Never print prompts, tool arguments or model text."""

import argparse
from collections import Counter
import json
from pathlib import Path
import traceback
from judge_v8.evidence import side, texts
from scripts.replay_flip_audit import METHODS, panel, read


def describe(trace):
    cli = trace.get("cli") or {}
    worker = trace.get("worker", trace)["turns"]
    final = (worker[-1].get("response") or {}) if worker else {}
    result = (cli.get("result") or "").strip()
    info = dict(
        status=trace.get("status"),
        reward=trace.get("reward"),
        finish=final.get("finish"),
        worker_status=final.get("status"),
        worker_reward=final.get("reward"),
        cli_error=bool(cli.get("is_error") or trace.get("error")),
        exit_code=cli.get("exit_code"),
        subtype=cli.get("subtype"),
        cli_chars=len(result),
        worker_steps=len(worker),
    )
    if "worker" not in trace:
        a = worker[-1]["action"] if worker else {}
        body = a.get("content")
        info.update(
            last_action="tool" if a.get("tool_calls") else "text" if body else "none",
            old_text_matches=isinstance(body, str) and bool(result) and body.strip() == result,
        )
        return info
    model = []
    errors = set()
    for i, t in enumerate(trace["turns"], 1):
        for block in (t.get("action") or {}).get("content") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                model.append((i, block))
        for msg in (t.get("response") or {}).get("messages", []):
            for b in msg.get("content") or []:
                if isinstance(b, dict) and b.get("type") == "tool_result" and b.get("is_error"):
                    errors.add(b.get("tool_use_id"))
    actual = []
    for w in worker:
        for call in w["action"].get("tool_calls", []):
            fn = call["function"]
            actual.append((fn["name"], json.loads(fn["arguments"])))
    calls = [(b["name"].removeprefix("mcp__amb__"), b.get("input")) for _, b in model]
    info.update(model_calls=len(calls), worker_calls=len(actual), error_receipts=len(errors))
    for j, (x, y) in enumerate(zip(calls, actual)):
        if x == y:
            continue
        step, b = model[j]
        left, right = x[1], y[1]
        detail = dict(
            ordinal=j + 1,
            turn=step,
            model=x[0],
            worker=y[0],
            error_receipt=b.get("id") in errors,
            parallel=sum(i == step for i, _ in model),
            model_found_in_worker=[k + 1 for k, z in enumerate(actual) if z == x][:5],
            worker_found_in_model=[k + 1 for k, z in enumerate(calls) if z == y][:5],
        )
        if isinstance(left, dict) and isinstance(right, dict):
            detail.update(
                extra_keys=sorted(left.keys() - right.keys()),
                missing_keys=sorted(right.keys() - left.keys()),
                changed=[
                    (
                        k,
                        type(left[k]).__name__,
                        type(right[k]).__name__,
                        str(left[k]).strip() == str(right[k]).strip(),
                    )
                    for k in sorted(left.keys() & right.keys())
                    if left[k] != right[k]
                ],
            )
        info["mismatch"] = detail
        break
    filtered = [x for x, (_, b) in zip(calls, model) if b.get("id") not in errors]
    info["after_error_filter_exact"] = filtered == actual

    def encode(a):
        return json.dumps(a, sort_keys=True)

    info["same_multiset"] = Counter(map(encode, calls)) == Counter(map(encode, actual))
    last = trace["turns"][-1] if trace["turns"] else {}
    content = (last.get("action") or {}).get("content", [])
    answer = "\n".join(texts({"content": content})).strip()
    info.update(
        last_stop=last.get("stop_reason"),
        last_text_chars=len(answer),
        text_matches=bool(answer) and answer == result,
        missing_input=[i for i, b in model if "input" not in b],
    )
    return info


def audit_side(c, v, folder, legacy):
    try:
        side(c, v, folder, legacy)
        return "ok", {}
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OSError) as exc:
        loc = traceback.extract_tb(exc.__traceback__)[-1]
        error = type(exc).__name__
        if type(exc) in (KeyError, ValueError):
            error += " " + str(exc)[:70]
        origin = Path(loc.filename).name + ":" + str(loc.lineno)
    try:
        info = describe(read(folder / v["trace"]))
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, OSError) as exc:
        info = {"diagnostic": type(exc).__name__}
    return error, dict(location=origin, **info)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("/mnt/workspace/amb-judge-v8"))
    ap.add_argument("--first", type=Path, required=True)
    ap.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b/replay/fixed"),
    )
    a = ap.parse_args()
    first = {}
    for line in (a.first / "first.jsonl").read_bytes().splitlines():
        f = json.loads(line)
        first[f["method"], f["stream"], f["position"]] = f
    checked = {}
    pairs = 0
    for m in METHODS:
        dest = a.out / m
        if not (dest / "panel.json").exists():
            continue
        items = [i for i in read(dest / "panel.json")["items"] if i["review"]]
        if not items:
            continue
        group = (
            "b012"
            if m in ("streamicl", "chunk-rag")
            else "baselines"
            if m == "recent-context"
            else "memory-Qwen3.5-9B"
        )
        root = a.root / group / "stage2" / m
        src, cases = panel(root)
        lookup = {(c["stream"], c["source_position"]): c for c in cases}
        for i in items:
            pairs += 1
            meta = read(dest / (i["id"] + ".json"))["meta"]
            slug, pos = meta["stream"], meta["position"]
            c = lookup[slug, pos]
            states = {"First": c["online"], **{f"M{v['round']}": v for v in c["replay"]}}
            print(i["id"], m, meta["target"], meta["before"], meta["after"], i["review"])
            for label in (meta["before"], meta["after"]):
                key = m, slug, pos, label
                if key in checked:
                    print(label, "already checked", checked[key])
                    continue
                online = label == "First"
                legacy = first.get((m, slug, pos)) if online else None
                err, details = audit_side(
                    c, states[label], (src if online else root) / slug, legacy
                )
                checked[key] = err
                print(label, err, json.dumps(details, separators=(",", ":")) if details else "")
    if not pairs:
        raise SystemExit("No review pairs found. Check --out.")
    print("Pairs", pairs, "unique sides", len(checked), dict(Counter(checked.values())))


if __name__ == "__main__":
    main()
