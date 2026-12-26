"""E8: paired read-only evaluation of a frozen online run at five boundaries."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from io import StringIO
from pathlib import Path
from time import monotonic

from agentmemorybench.environments import Controller
from agentmemorybench.environments.locomo import PUBLIC
from agentmemorybench.evaluation.locomo import MODEL, online_judge
from agentmemorybench.evaluation.replay import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    MARKS,
    aggregate,
    metrics,
    paired_gains,
    sample,
)
from agentmemorybench.execution.event import Event
from agentmemorybench.execution.retry import run_stage
from agentmemorybench.memories.base import MemoryQuery
from agentmemorybench.memories.budget import DEFAULT_BUDGET, pack_memory
from agentmemorybench.memories.registry import METHODS, settings_for
from agentmemorybench.memories.runtime import StreamContext
from agentmemorybench.snapshots import Snapshots, digest, snapshot_view


def probe(ctx, mark, pos, dest, controller, grade, retries, *, target=None, oracle=None):
    spec = ctx.plan
    config = {k: spec[k] for k in ("model", "effort", "executable", "timeout")}
    stage = partial(
        run_stage,
        position=pos,
        total_events=len(spec["events"]),
        progress=None,
        retries=retries,
        global_pause=None,
    )
    current = Event(pos, spec["events"][pos] if target is None else target, None, stage)
    candidates = []
    with snapshot_view(ctx, mark) if oracle is None else nullcontext() as view:
        if oracle is not None:

            def recall(text):
                current.record["injected_chars"] = len(oracle)
                current.record["injected_tokens"] = len(
                    ctx.encoder.encode(oracle, add_special_tokens=False).ids
                )
                return oracle
        elif METHODS[spec["memory"]].access == "skill":
            config["skills_dir"] = view
            recall = None
        else:

            def recall(text):
                start = monotonic()
                items = view(MemoryQuery(pos, current.task, text), usage=current.search)
                current.record["search_elapsed_s"] = monotonic() - start
                candidates[:] = [asdict(x) for x in items]
                return pack_memory(
                    items,
                    ctx.encoder,
                    ctx.memory_tokens,
                    current.record,
                    recent=METHODS[spec["memory"]].access == "recent",
                )

        current.prepare(
            recall, config, controller, dest, grade, StringIO(), persist=False, first=False
        )
    return dict(
        record=current.record,
        candidates=candidates,
        score=current.score,
        search=vars(current.search),
        grading=current.grading,
    )


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def replay(run, questions, dest, args, slug):
    series = Snapshots(run)
    spec = series.spec
    method = spec["memory"]
    if (
        method != args.memory
        or spec["model"] != args.model
        or not spec["judge"]
        or spec["judge_model"] != MODEL
    ):
        raise ValueError(f"Source method, model or judge mismatch: {run}")
    if json.loads((run / "cost.json").read_bytes())["events"] != series.total:
        raise ValueError(f"Incomplete stream: {run}")
    if digest(questions) != spec["references_sha256"]:
        raise ValueError("QA references changed")
    if set(series.data["points"]) != set(series.ends):
        raise ValueError("Missing snapshots. Verify the source with scripts.snapshots")
    budget = spec.get("retrieval", spec.get(method, {})).get("memory_tokens", DEFAULT_BUDGET)
    tokenizer = args.tokenizer if METHODS[method].uses_budget else None
    if not args.report_only:
        for k, v in settings_for(method, tokenizer, budget, "local").items():
            if spec.get(k) != v:
                raise ValueError(f"Source settings differ: {k}")
    selections = sample(spec, None if args.full else args.per_kind)
    plan = dict(version=1, snapshots=series.data, targets=[list(t) for t in selections])
    if args.frozen_null:
        plan["frozen_null"] = "first-post-segment"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "plan.json"
    if path.exists() or args.report_only:
        if json.loads(path.read_bytes()) != plan:
            raise ValueError(f"Different replay plan at {dest}")
    else:
        save(path, plan)
    jobs = [(i, j, p, k) for i in MARKS for j, p, k in selections if j <= i]
    print(dest, len(jobs), "probes")
    if args.plan_only:
        return
    encoder = None
    if tokenizer and not args.report_only:
        from tokenizers import Tokenizer

        encoder = Tokenizer.from_file(str(tokenizer))
        encoder.no_padding()
        encoder.no_truncation()
    ctx = StreamContext(run, [], encoder, "local", None, spec, PUBLIC, budget)
    controller = None if args.report_only else Controller()
    scores = {}
    cases = {}
    for j, p, k in selections:
        task = spec["events"][p]
        checkpoint = f"checkpoints/{p:06d}.done.json"
        original = json.loads((run / checkpoint).read_bytes())["record"]
        task_name = task.get("task", "locomo")
        target_id = task["qa_id"] if k == "qa" else f"{task_name}/{task['index']}"
        cases[p] = dict(
            stream=slug,
            seed=spec["seed"],
            history=spec["history"],
            method=method,
            kind=k,
            task=task_name,
            target_id=target_id,
            source_position=p,
            segment=j,
            online=dict(
                reward=original["reward"], checkpoint=checkpoint, trace=original.get("trace")
            ),
            replay=[],
        )
    with nullcontext() if args.report_only else online_judge(questions) as grade:
        for i, j, p, k in jobs:
            folder = dest / f"{i:03d}"
            result = folder / f"{p:06d}.json"
            cutoff = j if args.frozen_null else i
            if result.exists() or args.report_only:
                row = json.loads(result.read_bytes())
            else:
                folder.mkdir(exist_ok=True)
                row = probe(ctx, cutoff, p, folder, controller, grade, args.retries)
                row.update(
                    snapshot=cutoff,
                    evaluation_round=i,
                    segment=j,
                    source_position=p,
                    online=cases[p]["online"]["reward"],
                )
                save(result, row)
                print(f"Saved M{i} T{j} {k} {p}")
            rec = row["record"]
            target = cases[p]["target_id"]
            actual = rec["qa_id"] if k == "qa" else f"{rec['task']}/{rec['index']}"
            if target != actual or rec["position"] != p:
                raise ValueError(f"Replay target mismatch: {result}")
            if (
                row["snapshot"],
                row.get("evaluation_round", i),
                row["segment"],
                row["source_position"],
                rec["kind"],
                row["online"],
            ) != (cutoff, i, j, p, k, cases[p]["online"]["reward"]):
                raise ValueError(f"Replay record does not match panel: {result}")
            scores[i, p] = rec["reward"]
            cases[p]["replay"].append(
                dict(
                    round=i,
                    snapshot=cutoff,
                    reward=rec["reward"],
                    result=result.relative_to(dest).as_posix(),
                    trace=f"{i:03d}/" + rec["trace"],
                )
            )
    summary = metrics(scores, selections)
    save(dest / "metrics.json", summary)
    return spec["seed"], summary, list(cases.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Online suite directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory", choices=METHODS, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--stream", help="Plan slug without method prefix")
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument(
        "--full", action="store_true", help="Replay every scored target in each eligible snapshot"
    )
    panel.add_argument(
        "--per-kind", type=int, default=5, help="Pilot probes per kind per segment (default 5)"
    )
    parser.add_argument(
        "--frozen-null",
        action="store_true",
        help="Repeat each segment on its own first post-segment snapshot",
    )
    parser.add_argument("--retries", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true")
    mode.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild analysis from completed probes without inference",
    )
    args = parser.parse_args()
    src = args.source.resolve()
    if args.output.resolve().is_relative_to(src) or args.per_kind < 1 or args.retries < 0:
        parser.error("Use separate output, positive sample count and nonnegative retries")
    batch = json.loads((src / "batch.json").read_bytes())
    streams = [s for s in batch["streams"] if s.endswith(("/locomo-2", "/locomo-6"))]
    if args.stream:
        if args.stream not in streams:
            parser.error("Unknown source stream")
        streams = [args.stream]
    if not streams or batch["settings"]["suite"] not in ("stage1", "stage2"):
        parser.error("Expected a Stage 1 or Stage 2 suite with histories 2 and 6")
    root = args.output / "frozen-null" if args.frozen_null else args.output
    dest = root / batch["settings"]["suite"] / args.memory
    runs = src / "runs"
    if args.memory != "none":
        runs = runs / args.memory
    results = []
    cases = []
    for slug in streams:
        result = replay(
            runs / slug, src / "plans" / slug / "questions.jsonl", dest / slug, args, slug
        )
        if result:
            seed, stats, panel_rows = result
            results.append((seed, stats))
            cases.extend(panel_rows)
    if not results:
        return
    report_dir = dest / args.stream if args.stream else dest
    report = aggregate(results)
    report["paired"] = paired_gains(cases)
    report["source_runs"] = str(runs)
    report["replay_root"] = str(dest.resolve())
    report["panel"] = "full" if args.full else dict(per_kind=args.per_kind)
    report["mode"] = "frozen-null" if args.frozen_null else "replay"
    report["streams"] = streams
    report["bootstrap"] = dict(unit="target_id", draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED)
    index = report_dir / "cases.jsonl"
    with index.with_suffix(".tmp").open("w", encoding="utf8") as f:
        for case in cases:
            print(json.dumps(case, ensure_ascii=False), file=f)
    index.with_suffix(".tmp").replace(index)
    save(report_dir / "summary.json", report)
    print("Report", report_dir)


if __name__ == "__main__":
    main()
