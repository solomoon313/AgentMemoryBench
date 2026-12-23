"""E8: paired read-only evaluation of a frozen online run at five boundaries."""

import argparse
import json
from dataclasses import asdict
from functools import partial
from io import StringIO
from pathlib import Path
from time import monotonic

from agentmemorybench.environments import Controller
from agentmemorybench.environments.locomo import PUBLIC
from agentmemorybench.evaluation.locomo import MODEL, online_judge
from agentmemorybench.evaluation.replay import MARKS, aggregate, metrics, sample
from agentmemorybench.execution.event import Event
from agentmemorybench.execution.retry import run_stage
from agentmemorybench.memories.base import MemoryQuery
from agentmemorybench.memories.budget import DEFAULT_BUDGET, pack_memory
from agentmemorybench.memories.registry import METHODS, settings_for
from agentmemorybench.memories.runtime import StreamContext
from agentmemorybench.snapshots import Snapshots, digest, snapshot_view


def probe(ctx, mark, pos, dest, controller, grade, retries):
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
    current = Event(pos, spec["events"][pos], None, stage)
    candidates = []
    with snapshot_view(ctx, mark) as view:
        if METHODS[spec["memory"]].access == "skill":
            config["skills_dir"] = view
            recall = None
        else:

            def recall(text):
                start = monotonic()
                items = view(MemoryQuery(pos, current.task, text), usage=current.search)
                current.record["search_elapsed_s"] = monotonic() - start
                candidates[:] = [asdict(x) for x in items]
                return pack_memory(items, ctx.encoder, ctx.memory_tokens, current.record)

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


def replay(run, questions, dest, args):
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
    for k, v in settings_for(method, tokenizer, budget, "local").items():
        if spec.get(k) != v:
            raise ValueError(f"Source settings differ: {k}")
    selections = sample(spec, args.per_kind)
    plan = dict(version=1, snapshots=series.data, targets=[list(t) for t in selections])
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "plan.json"
    if path.exists():
        if json.loads(path.read_bytes()) != plan:
            raise ValueError(f"Different replay plan at {dest}")
    else:
        save(path, plan)
    jobs = [(i, j, p, k) for i in MARKS for j, p, k in selections if j <= i]
    print(dest, len(jobs), "probes")
    if args.plan_only:
        return
    encoder = None
    if tokenizer:
        from tokenizers import Tokenizer

        encoder = Tokenizer.from_file(str(tokenizer))
        encoder.no_padding()
        encoder.no_truncation()
    ctx = StreamContext(run, [], encoder, "local", None, spec, PUBLIC, budget)
    controller = Controller()
    scores = {}
    with online_judge(questions) as grade:
        for i, j, p, k in jobs:
            folder = dest / f"{i:03d}"
            folder.mkdir(exist_ok=True)
            result = folder / f"{p:06d}.json"
            if result.exists():
                row = json.loads(result.read_bytes())
            else:
                row = probe(ctx, i, p, folder, controller, grade, args.retries)
                row.update(
                    snapshot=i,
                    segment=j,
                    source_position=p,
                    online=json.loads((run / "checkpoints" / f"{p:06d}.done.json").read_bytes())[
                        "record"
                    ]["reward"],
                )
                save(result, row)
                print(f"Saved M{i} T{j} {k} {p}")
            scores[i, p] = row["record"]["reward"]
    summary = metrics(scores, selections)
    save(dest / "metrics.json", summary)
    return spec["seed"], summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Online suite directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory", choices=METHODS, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--stream", help="Plan slug without method prefix")
    parser.add_argument("--per-kind", type=int, default=5)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--plan-only", action="store_true")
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
    dest = args.output / batch["settings"]["suite"] / args.memory
    runs = src / "runs"
    if args.memory != "none":
        runs = runs / args.memory
    results = []
    for slug in streams:
        results.append(
            replay(runs / slug, src / "plans" / slug / "questions.jsonl", dest / slug, args)
        )
    if not args.plan_only and not args.stream:
        save(dest / "summary.json", aggregate(results))


if __name__ == "__main__":
    main()
