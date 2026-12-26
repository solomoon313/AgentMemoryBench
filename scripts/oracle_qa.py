"""QA-only gold dialogue evidence control on immutable none streams."""

import argparse
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from datetime import timedelta
from functools import partial
from io import StringIO
from pathlib import Path

SIZES = {"single": 597, "stage1": 2985, "stage2": 597}
TASKS = {
    "single": ["locomo"],
    "stage1": ["db", "os", "kg", "alfworld", "webshop"],
    "stage2": ["balanced-5"],
}


def evidence_index(public):
    sessions = {}
    for line in (public / "conversations.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        if r["conversation_idx"] in (2, 6):
            for s in r["sessions"]:
                sessions[r["conversation_idx"], s["session_index"]] = s
    questions = {}
    for line in (public / "questions.jsonl").read_bytes().splitlines():
        q = json.loads(line)
        questions[q["conversation_idx"], q["qa_id"]] = q
    return sessions, questions


def evidence(plan, index):
    sessions, questions = index
    seen = {}
    for pos, e in enumerate(plan["events"]):
        if e["kind"] == "session":
            s = sessions[plan["history"], e["session"]]
            lines = [f"{m['speaker']}: {m['text']}" for m in s["messages"]]
            if "\n".join([s["date_time"], *lines]) != e["text"]:
                raise ValueError(f"Source conversation differs at {pos}")
            for m, line in zip(s["messages"], lines):
                seen[m["dia_id"]] = f"{s['date_time']} {line}"
        elif e["kind"] == "qa":
            q = questions[plan["history"], e["qa_id"]]
            ids = set(q["evidence"])
            if q["question"] != e["question"] or not ids or not ids.issubset(seen):
                raise ValueError(
                    f"Unmatched question or missing/future evidence: {e['qa_id']}"
                )
            ordered = [i for i in seen if i in ids]
            yield pos, ordered, "\n".join(seen[i] for i in ordered)


def main():
    from tokenizers import Tokenizer
    from agentmemorybench.environments.locomo import PUBLIC
    from agentmemorybench.evaluation.locomo import MODEL, online_judge
    from agentmemorybench.execution.event import Event
    from agentmemorybench.execution.retry import run_stage
    from agentmemorybench.snapshots import digest
    from scripts.replay import save

    ap = argparse.ArgumentParser()
    for key in ("source", "output", "tokenizer"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--memory", choices=["oracle"], required=True)
    ap.add_argument("--suite", choices=SIZES, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args()
    index = evidence_index(PUBLIC)
    enc = Tokenizer.from_file(str(a.tokenizer))
    enc.no_padding()
    enc.no_truncation()
    jobs, streams, tokens = [], {}, {}
    meta = dict(
        protocol="oracle-visible-v1",
        suite=a.suite,
        model=a.model,
        judge=MODEL,
        tokenizer=digest(a.tokenizer),
        questions=digest(PUBLIC / "questions.jsonl"),
        dialogues=digest(PUBLIC / "conversations.jsonl"),
        runs={},
    )
    for seed in (1, 2, 3):
        for hist in (2, 6):
            for task in TASKS[a.suite]:
                slug = f"{task}/seed-{seed}/locomo-{hist}"
                src = a.source / "runs" / slug
                refs = a.source / "plans" / slug / "questions.jsonl"
                path = src / "manifest.json"
                plan = json.loads(path.read_bytes())
                if (
                    (plan["memory"], plan["task"], plan["seed"], plan["history"])
                    != ("none", task, seed, hist)
                    or plan["model"] != a.model
                    or not plan["judge"]
                    or plan["judge_model"] != MODEL
                    or digest(refs) != plan["references_sha256"]
                    or json.loads((src / "cost.json").read_bytes())["events"]
                    != len(plan["events"])
                ):
                    raise ValueError(f"Check frozen none run {src}")
                meta["runs"][slug] = digest(path)
                streams[slug] = plan, refs
                start = len(jobs)
                for pos, ids, text in evidence(plan, index):
                    if text not in tokens:
                        tokens[text] = len(
                            enc.encode(text, add_special_tokens=False).ids
                        )
                    if not 0 < tokens[text] <= 16384:
                        raise ValueError(f"Evidence outside 16K budget: {slug}/{pos}")
                    jobs.append((slug, pos, ids, text))
                if len(jobs) - start != {2: 97, 6: 102}[hist]:
                    raise ValueError(f"QA count mismatch: {slug}")
    out = a.output / a.suite
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "plan.json"
    meta.update(planned=len(jobs), max_tokens=max(tokens.values()))
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != meta:
            raise ValueError("Oracle inputs changed, choose another output")
    else:
        save(manifest, meta)
    print(
        "READY",
        a.suite,
        len(streams),
        "streams",
        len(jobs),
        "QA max tokens",
        meta["max_tokens"],
        flush=True,
    )
    if a.plan_only:
        return
    scores = {}
    pending = []
    for slug, pos, ids, text in jobs:
        path = out / slug / f"{pos:06}.json"
        if path.exists():
            scores[slug, pos] = json.loads(path.read_bytes())["reward"]
        else:
            pending.append((slug, pos, ids, text, path))
    before = len(scores)
    started = time.monotonic()

    def status(state):
        n = len(scores) - before
        eta = (
            str(
                timedelta(
                    seconds=int(
                        (time.monotonic() - started) * (len(jobs) - len(scores)) / n
                    )
                )
            )
            if n
            else "-"
        )
        msg = f"{state} {len(scores)}/{len(jobs)} ETA {eta}"
        (out / "status.md").write_text(msg + "\n")
        print(msg, flush=True)

    status("RUNNING")
    current = None
    try:
        with ExitStack() as stack:
            for slug, pos, ids, text, path in pending[: a.limit]:
                plan, refs = streams[slug]
                if slug != current:
                    stack.close()
                    grade = stack.enter_context(online_judge(refs))
                    current = slug
                checkpoints = path.parent / "checkpoints"
                checkpoints.mkdir(parents=True, exist_ok=True)
                stage = partial(
                    run_stage,
                    position=pos,
                    total_events=len(plan["events"]),
                    progress=None,
                    retries=2,
                    global_pause=None,
                )
                item = Event(pos, plan["events"][pos], checkpoints, stage)
                config = {
                    k: plan[k] for k in ("model", "effort", "executable", "timeout")
                }
                item.record.update(
                    injected_chars=len(text), injected_tokens=tokens[text]
                )
                print("START", slug, pos, item.event["qa_id"], flush=True)
                item.prepare(
                    lambda _: text,
                    config,
                    None,
                    path.parent,
                    grade,
                    StringIO(),
                    persist=True,
                    first=False,
                )
                reward = item.record["reward"]
                save(
                    path,
                    dict(
                        method="oracle",
                        stream=slug,
                        position=pos,
                        evidence_ids=ids,
                        reward=reward,
                        record=item.record,
                        score=item.score,
                        grading=item.grading,
                    ),
                )
                scores[slug, pos] = reward
                status("RUNNING")
    except (Exception, KeyboardInterrupt):
        status("PAUSED")
        raise
    per_stream = defaultdict(list)
    for (slug, pos), reward in scores.items():
        per_stream[slug].append(reward == 1)
    done = len(scores) == len(jobs)
    save(
        out / "summary.json",
        dict(
            complete=done,
            planned=len(jobs),
            saved=len(scores),
            streams={k: dict(success=sum(v), n=len(v)) for k, v in per_stream.items()},
        ),
    )
    status("COMPLETED" if done else "PARTIAL")


if __name__ == "__main__":
    main()
