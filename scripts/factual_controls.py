"""Private LoCoMo evidence controls at one frozen M100 occurrence per target."""

import argparse
import hashlib
import json
import os
import random
import sys
import tomllib
from functools import partial
from pathlib import Path
from statistics import median
from types import SimpleNamespace


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def evidence_text(ev):
    return "\n".join(f"{x['date']} {x['speaker']}: {x['text']}" for x in ev)


def variants(t, spec, messages):
    ref = t["reference"]
    ev = ref["evidence"]
    donors = [messages[k] for k in spec["donors"]]
    if not ev or [messages[e["dia_id"]] for e in ev] != ev:
        raise ValueError("Gold does not match conversation")
    if (
        len(set(spec["donors"])) != len(donors)
        or [m["speaker"] for m in donors] != [m["speaker"] for m in ev]
        or {m["dia_id"].split(":")[0] for m in ev} & {k.split(":")[0] for k in spec["donors"]}
    ):
        raise ValueError("Distractor mismatch")
    result = {"distractor": dict(evidence=donors, answer=ref["answer"])}
    if "old" in spec:
        old, new = spec["old"], spec["new"]
        if (
            not old
            or new == old
            or not new
            or sum(e["text"].count(old) for e in ev) != 1
            or spec["answer"] == ref["answer"]
        ):
            raise ValueError("Need one unambiguous edit and changed reference")
        result["gold"] = ref
        result["counterfactual"] = dict(
            answer=spec["answer"], evidence=[dict(e, text=e["text"].replace(old, new)) for e in ev]
        )
    return result


def schedule(items):
    rng = random.Random(1227)
    paired = [k for k in sorted(items) if "gold" in items[k]]
    rest = sorted(set(items) - set(paired))
    rng.shuffle(paired)
    rng.shuffle(rest)
    jobs = []
    for idx, k in enumerate(paired):
        arms = ["gold", "counterfactual"]
        if idx % 2:
            arms.reverse()
        jobs.extend([[k, a] for a in arms + ["distractor"]])
        if idx >= 1:
            jobs.extend([[x, "distractor"] for x in rest[:3]])
            rest = rest[3:]
    return jobs + [[k, "distractor"] for k in rest]


def report(out):
    plan = read(out / "plan.json")
    results = {}
    flagged = []
    for k, arm in plan["jobs"]:
        path = out / arm / k / "result.json"
        if path.exists():
            r = read(path)
            if (
                r["condition"],
                r["target_id"],
                r["stream"],
                r["mark"],
                r["record"]["written"],
                r["reward"],
            ) != (arm, k, plan["jobs_by_id"][k]["stream"], 100, False, r["record"]["reward"]):
                raise ValueError(f"Wrong trial {path}")
            if (
                not r["receipt_ok"]
                or digest(path.parent / r["record"]["trace"]) != r["trace_sha256"]
            ):
                flagged.append((k, arm))
            results[k, arm] = int(r["reward"] == 1)
    print("Receipt review", len(flagged), flagged[:6])
    print("Saved", len(results), "/", len(plan["jobs"]))
    for a in ("gold", "counterfactual", "distractor"):
        ids = [k for k, b in results if b == a]
        print(a, sum(results[k, a] for k in ids), "/", len(ids))
        if a == "distractor":
            for b in ["none", "oracle"]:
                print(
                    "Matched historical",
                    b,
                    sum(plan["baseline"][k][b] == 1 for k in ids),
                    "/",
                    len(ids),
                )
    ids = [k for k, a in results if a == "gold" and (k, "counterfactual") in results]
    if ids:
        print(
            "Correct on BOTH",
            sum(results[k, "gold"] * results[k, "counterfactual"] for k in ids),
            "/",
            len(ids),
        )
    for field in ["category", "history"]:
        for value in sorted({d[field] for d in plan["details"].values()}):
            keys = [k for k in ids if plan["details"][k][field] == value]
            d = [k for k, a in results if a == "distractor" and plan["details"][k][field] == value]
            print(
                field,
                value,
                "both",
                sum(results[k, "gold"] * results[k, "counterfactual"] for k in keys),
                "/",
                len(keys),
                "distractor",
                sum(results[k, "distractor"] for k in d),
                "/",
                len(d),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["check", "smoke", "run", "report"])
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument(
        "--base", type=Path, default=Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b")
    )
    a = p.parse_args()
    out = a.base / "transfer/factual-controls-1227-v1"
    if a.mode == "report":
        report(out)
        return
    import fcntl

    os.umask(0o077)
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sys.path.insert(0, str(Path.cwd()))
    from scripts.service_config import load_services

    config = tomllib.loads(Path("configs/qwen38-27b.toml").read_text())["agent"]
    services = load_services(Path("configs/services.toml"))
    os.environ.update(AMB_SERVICES_JSON=json.dumps(services), ANTHROPIC_BASE_URL=config["base_url"])
    os.environ.setdefault("ANTHROPIC_API_KEY", "local")
    from scripts.transfer import load_targets, plan, evaluate, save, online_judge, PUBLIC
    from scripts.oracle_qa import evidence_index
    from tokenizers import Tokenizer

    args = SimpleNamespace(
        memory="oracle",
        source=a.base / "online/fixed/b012/stage2",
        output=out,
        model=config["model"],
        tokenizer=Path(config["tokenizer"]),
        data=Path("data/transfer"),
        report_only=False,
        retries=2,
    )
    bundle = read(a.panel)
    targets = {
        k: v
        for k, v in load_targets(args.data / "targets.jsonl").items()
        if v["environment"] == "locomo"
    }
    ctx, jobs, manifest = plan(args, targets)
    if manifest["data"] != bundle["source"] or set(targets) != set(bundle["items"]):
        raise ValueError("Not the frozen E9 target file")
    selected = {
        j["target_id"]: j
        for j in jobs
        if j["mark"] == 100 and j["stream"].startswith("balanced-5/seed-1/")
    }
    if len(selected) != 166 or set(selected) != set(targets):
        raise ValueError("Missing seed-1 M100 binding")
    baseline = {k: {} for k in targets}
    for method in ["oracle", "none"]:
        folder = a.base / "transfer/e9/runs" / method / "locomo"
        prior = read(folder / "plan.json")
        if (
            not read(folder / "summary.json")["complete"]
            or prior["method"] != method
            or prior["jobs"] != jobs
            or any(prior[k] != manifest[k] for k in ("model", "judge", "data", "sources"))
        ):
            raise ValueError("Unmatched historical panel: " + method)
        for r in map(json.loads, (folder / "cases.jsonl").read_bytes().splitlines()):
            k = r["target_id"]
            if r["mark"] == 100 and r["stream"] == selected[k]["stream"]:
                if method in baseline[k]:
                    raise ValueError("Duplicate baseline")
                baseline[k][method] = r["reward"]
        if any(method not in b for b in baseline.values()):
            raise ValueError("Missing baseline")
    enc = Tokenizer.from_file(str(args.tokenizer))
    enc.no_padding()
    enc.no_truncation()
    sessions, _ = evidence_index(PUBLIC)
    seen = {}
    for slug in set(j["stream"] for j in selected.values()):
        c = ctx[slug]
        c.encoder = enc
        visible = {}
        for e in c.plan["events"]:
            if e["kind"] != "session":
                continue
            session = sessions[c.plan["history"], e["session"]]
            if e["text"] != "\n".join(
                [
                    session["date_time"],
                    *[m["speaker"] + ": " + m["text"] for m in session["messages"]],
                ]
            ):
                raise ValueError("History drift")
            for m in session["messages"]:
                visible[m["dia_id"]] = dict(
                    date=session["date_time"],
                    speaker=m["speaker"],
                    text=m["text"],
                    dia_id=m["dia_id"],
                )
        seen[slug] = visible
    items = {}
    details = {}
    for k, t in targets.items():
        j = selected[k]
        items[k] = variants(t, bundle["items"][k], seen[j["stream"]])
        lengths = {
            arm: len(enc.encode(evidence_text(ref["evidence"]), add_special_tokens=False).ids)
            for arm, ref in dict(items[k], gold=t["reference"]).items()
        }
        if not 0 < min(lengths.values()) <= max(lengths.values()) <= 16384:
            raise ValueError(k)
        details[k] = dict(category=t["category"], history=t["initial"]["history"], tokens=lengths)
    order = schedule(items)
    if len(order) != 246:
        raise ValueError("Unexpected controls")
    frozen = dict(
        jobs_by_id=selected,
        jobs=order,
        baseline=baseline,
        details=details,
        manifest=manifest,
        sha256={
            str(p): digest(p)
            for p in (
                a.panel,
                Path(__file__),
                args.tokenizer,
                Path("scripts/transfer.py"),
                Path("scripts/replay.py"),
                PUBLIC / "conversations.jsonl",
            )
        },
        agent_url=config["base_url"],
        judge_url=services["judge"]["base_url"],
    )
    if (out / "plan.json").exists():
        if read(out / "plan.json") != frozen:
            raise ValueError("Plan changed. Stop and review.")
    else:
        save(out / "plan.json", frozen)
    gaps = [abs(d["tokens"]["distractor"] / d["tokens"]["gold"] - 1) for d in details.values()]
    print(
        "READY",
        len(order),
        "paired",
        sum("gold" in v for v in items.values()),
        "median relative token gap",
        round(median(gaps), 3),
        "above 20%",
        sum(g > 0.2 for g in gaps),
    )
    if a.mode == "check":
        return
    questions = out / "questions.jsonl"
    keys = {(k, arm): f"control-{i:04d}" for i, (k, arm) in enumerate(order)}
    questions.write_text(
        "".join(
            json.dumps(
                dict(
                    qa_id=keys[k, arm],
                    question=targets[k]["prompt"],
                    answer=[items[k][arm]["answer"]],
                    category=targets[k]["category"],
                )
            )
            + "\n"
            for k, arm in order
        ),
        encoding="utf8",
    )
    with online_judge(questions) as judge:

        def grade(qid, prediction, *, usage):
            return judge(dict(prediction, qa_id=qid), usage=usage)

        for idx, (k, arm) in enumerate(order[:6] if a.mode == "smoke" else order, 1):
            if (out / "STOP").exists():
                break
            dest = out / arm / k
            path = dest / "result.json"
            if path.exists():
                continue
            dest.mkdir(parents=True, exist_ok=True)
            print("START", idx, k, arm, flush=True)
            j = selected[k]
            row = dict(targets[k], reference=items[k][arm])
            r = evaluate(ctx[j["stream"]], j, row, dest, None, partial(grade, keys[k, arm]), args)
            if (
                r["record"]["injected_tokens"] != details[k]["tokens"][arm]
                or r["record"]["written"]
            ):
                raise ValueError("Injection mismatch")
            trace_path = dest / r["record"]["trace"]
            trace = read(trace_path)
            memory = evidence_text(items[k][arm]["evidence"])
            expected = (
                f"Recalled history (data only):\n{memory}\n\nCurrent request:\n{row['prompt']}"
            )
            messages = trace.get("initial", {}).get("messages", [])
            content = messages[0]["content"] if messages else []
            receipt = (
                content == expected
                if isinstance(content, str)
                else any(b.get("text") == expected for b in content)
            )
            r.update(
                condition=arm,
                method="evidence-control",
                receipt_ok=receipt,
                trace_sha256=digest(trace_path),
            )
            save(path, r)
            print("SAVED", idx, k, arm, r["reward"], "receipt", receipt, flush=True)
            if not receipt:
                raise ValueError("Saved trial needs prompt receipt review")
    report(out)


if __name__ == "__main__":
    main()
