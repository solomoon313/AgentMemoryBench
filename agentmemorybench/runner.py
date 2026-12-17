"""Run a frozen mixed stream with synchronous per-question LoCoMo grading."""

import argparse
import json
import time
from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from pathlib import Path

from . import siliconflow
from .agents.claude_code import check_result, run_claude, run_episode
from .checkpoints import load_completed, terminal_trace, worker_turns, original_request
from .environments import Controller
from .environments.controller import DEFAULT_URL
from .environments.locomo import PUBLIC
from .environments.session import tool_observations
from .evaluation.efficiency import event_cost, summarize
from .evaluation.locomo import MODEL as JUDGE_MODEL
from .evaluation.locomo import online_judge
from .memories import retrieval
from .memories.runtime import MEMORIES, open_memory, settings_for
from .memories.base import MemoryEvent, MemoryItem, MemoryQuery, MemoryUsage

DEFAULT_BUDGET = 16384


class StreamPaused(Exception):
    """Another stream requested a batch stop at the next safe boundary."""


def pack_memory(items: list[MemoryItem], encoder, budget: int, record: dict) -> str:
    """Keep the longest ranked prefix of whole items. Only item one may be split."""
    texts = [item.content for item in items]
    payload = "\n\n".join(texts)
    count = len(items)
    raw = used = None if payload else 0
    partial = False
    if payload and encoder:
        encoded = encoder.encode(payload, add_special_tokens=False)
        raw = used = len(encoded.ids)
        while used > budget and count > 1:
            count -= 1
            payload = "\n\n".join(texts[:count])
            encoded = encoder.encode(payload, add_special_tokens=False)
            used = len(encoded.ids)
        if used > budget:
            partial = True
            end = encoded.offsets[budget][0]
            while len(encoder.encode(payload[:end], add_special_tokens=False).ids) > budget:
                end -= 1
            payload = payload[:end]
            used = len(encoder.encode(payload, add_special_tokens=False).ids)
            count = int(bool(payload))
    record.update(
        retrieved_items=len(items),
        retrieved_tokens=raw,
        injected_items=count,
        injected_tokens=used,
        truncated_tokens=raw - used if raw is not None else None,
        truncated=partial or count < len(items),
        read_positions=[p for item in items[:count] for p in item.source_positions],
    )
    if items:
        record["retrieval"] = [
            dict(
                positions=item.source_positions,
                score=item.score,
                chunk=item.chunk,
                injected=i < count,
                truncated=partial and i == 0,
            )
            for i, item in enumerate(items)
        ]
    return payload


def _run_stage(
    label,
    operation,
    *args,
    position,
    total_events,
    progress,
    retries,
    global_pause,
    finish_current=False,
    **kwargs,
):
    if progress:
        progress(position, total_events, label)
    for attempt in range(retries + 1):
        if global_pause is not None and global_pause.is_set() and (attempt or not finish_current):
            raise StreamPaused
        try:
            return operation(*args, **kwargs)
        except (siliconflow.AccountPaused, ValueError, TypeError, KeyError, FileNotFoundError):
            if global_pause is not None:
                global_pause.set()
            raise
        except Exception as exc:
            if global_pause is not None and global_pause.is_set():
                raise StreamPaused from exc
            if attempt == retries:
                if global_pause is not None:
                    global_pause.set()
                raise
            delay = min(2**attempt, 30)
            message = f"{label} retry {attempt + 1}/{retries}"
            detail = str(exc).splitlines()[0] if str(exc) else ""
            detail = siliconflow.redact(detail)
            print(
                f"Event {position + 1} {message} in {delay}s ({type(exc).__name__}): {detail[:250]}",
                flush=True,
            )
            if progress:
                progress(position, total_events, message)
            if global_pause is None:
                time.sleep(delay)
            elif global_pause.wait(delay):
                raise StreamPaused from exc


class _Event:
    """One event from first lookup through the durable memory update."""

    def __init__(self, position, event, checkpoints, stage):
        self.position = position
        self.event = event
        self.kind = event["kind"]
        self.task = event.get("task", "locomo")
        self.checkpoints = checkpoints
        self.stage = stage
        self.started = time.monotonic()
        self.carried_s = 0.0
        self.record = dict(position=position, kind=self.kind, read_positions=[])
        self.search = MemoryUsage()
        self.grading = dict(judge_calls=0, judge_input_tokens=0, judge_output_tokens=0)
        self.cli = self.score = None
        self.messages = []

    def recall(self, text, *, bank, encoder, budget):
        before = time.monotonic()
        items = bank.search(MemoryQuery(self.position, self.task, text), usage=self.search)
        self.record["search_elapsed_s"] = round(time.monotonic() - before, 6)
        return pack_memory(items, encoder, budget, self.record)

    def restore(self, path):
        state = json.loads(path.read_text(encoding="utf-8"))
        self.record = state["record"]
        self.search = MemoryUsage(**state["search"])
        self.carried_s = state["elapsed_s"]
        self.started -= self.carried_s
        return state

    def save(self, path, **extra):
        state = dict(
            record=self.record,
            search=vars(self.search),
            elapsed_s=time.monotonic() - self.started,
            **extra,
        )
        path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")

    def answer(self, recall, config, grade, answers, run):
        question = self.event["question"]
        qid = self.event["qa_id"]
        pending = (
            self.checkpoints / f"{self.position:06d}.answer.json" if self.checkpoints else None
        )
        if pending and pending.exists():
            self.restore(pending)
            self.cli = self.record["cli"]
            print(f"Restored prediction: {qid}", flush=True)
        else:
            memory = self.stage("QA search", recall, question) if recall else ""

            def answer_qa():
                trace = dict(qa_id=qid, position=self.position)
                path = run / "traces" / "qa" / f"{self.position:06d}-{time.time_ns()}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    result = run_claude(
                        None, question=question, memory=memory, trace=trace, **config
                    )
                    trace["cli"] = result
                    check_result(result)
                finally:
                    path.write_text(
                        json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf8"
                    )
                self.record["trace"] = path.relative_to(run).as_posix()
                return result

            self.cli = self.stage("QA answer", answer_qa)
            self.record.update(qa_id=qid, cli=self.cli)
            if pending and grade:
                self.save(pending)
        prediction = dict(qa_id=qid, predicted_answer=self.cli["result"])
        print(json.dumps(prediction, ensure_ascii=False), file=answers, flush=True)
        if grade:
            before = time.monotonic()
            self.score = self.stage("QA judge", grade, prediction, usage=self.grading)
            self.record["judge_elapsed_s"] = round(time.monotonic() - before, 6)
            self.record["reward"] = self.score["llm_score"]
        self.messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": self.cli["result"]},
        ]

    def execute(self, recall, config, controller, run, recover_trace):
        saved = terminal_trace(run, self.event, config["model"]) if recover_trace else None
        index = self.event["index"]
        if saved:
            path, trace = saved
            print(f"Restored terminal trace: {path.name}", flush=True)
            self.carried_s = trace["elapsed_s"]
            self.started -= self.carried_s
            if "memory_search" in trace:
                logged = trace["memory_search"]
                self.record.update(logged["record"])
                self.search = MemoryUsage(**logged["search"])
            elif recall:
                # Pre-refactor traces have no search accounting. Reconstruct only the
                # provenance, keeping the unavailable original latency unknown.
                self.stage("Recover search", recall, original_request(trace)["content"])
                self.record["search_elapsed_s"] = None
            self.record["restored_terminal_trace"] = True
            if "error" in trace:
                self.record["cli_parse_error"] = trace["error"]
        else:
            path = self.stage(
                f"{self.task} #{index}",
                run_episode,
                controller,
                index,
                run / "traces",
                task=self.task,
                memory=recall or "",
                memory_trace=dict(record=self.record, search=vars(self.search)) if recall else None,
                **config,
            )
            trace = json.loads(path.read_text(encoding="utf-8"))
        turns = worker_turns(trace)
        self.cli = trace["cli"]
        self.record.update(
            task=self.task,
            index=index,
            trace=path.relative_to(run).as_posix(),
            status=trace.get("status"),
            reward=trace["reward"],
            actions=len(turns),
        )
        self.messages = [original_request(trace)]
        for step, turn in enumerate(turns, 1):
            if "response" not in turn:
                self.record.setdefault("missing_response_steps", []).append(step)
                continue
            self.messages.append(turn["action"])
            if turn["action"].get("tool_calls"):
                self.messages.extend(tool_observations(turn))

    def prepare(self, recall, config, controller, run, grade, answers, *, persist, first):
        if self.kind == "session":
            self.record["session"] = self.event["session"]
            self.messages = [{"role": "user", "content": self.event["text"]}]
            return

        # A scored target survives an outage during the subsequent memory write.
        ready = (
            self.checkpoints / f"{self.position:06d}.ready.json"
            if persist and self.checkpoints
            else None
        )
        if ready and ready.exists():
            state = self.restore(ready)
            self.cli, self.messages = state["cli"], state["messages"]
            self.score, self.grading = state["score"], state["grading"]
            if self.kind == "qa":
                prediction = dict(qa_id=self.event["qa_id"], predicted_answer=self.cli["result"])
                print(json.dumps(prediction, ensure_ascii=False), file=answers, flush=True)
            return
        if self.kind == "qa":
            self.answer(recall, config, grade, answers, run)
        elif self.kind == "execution":
            self.execute(recall, config, controller, run, recover_trace=self.checkpoints and first)
        else:
            raise ValueError(f"Unknown event kind {self.kind}")
        if ready:
            self.save(
                ready, cli=self.cli, messages=self.messages, score=self.score, grading=self.grading
            )

    def commit(self, bank, stream_started):
        observation = MemoryEvent(
            self.position, self.task, self.kind, self.messages, feedback=self.record.get("reward")
        )
        update = MemoryUsage()
        before = time.monotonic()
        self.stage(
            f"{self.kind} write", bank.update, observation, usage=update, finish_current=True
        )
        self.record.update(
            update_elapsed_s=round(time.monotonic() - before, 6),
            written=bool(update.actual_writes) if update.actual_writes is not None else None,
            elapsed_s=round(time.monotonic() - self.started, 6),
        )
        self.record["cost"] = event_cost(self.record, self.cli, self.search, update, self.grading)
        if self.checkpoints:
            item = dict(
                record=self.record, score=self.score, wall_s=time.monotonic() - stream_started
            )
            if isinstance(bank, retrieval.RetrievalMemory):
                item.update(bank.checkpoint(observation, update))
            path = self.checkpoints / f"{self.position:06d}.done.json"
            path.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")


def run_stream(
    manifest: Path,
    output: Path,
    controller: Controller,
    *,
    model: str,
    memory: str,
    effort: str = "medium",
    executable: str = "claude",
    timeout: float = 600,
    judge: bool = False,
    tokenizer: Path | None = None,
    memory_tokens: int = DEFAULT_BUDGET,
    embedding_backend: str = "local",
    resume_dir: Path | None = None,
    retries: int = 0,
    progress: Callable[..., None] | None = None,
    global_pause=None,
    judge_slots=None,
    memory_slots=None,
    data: Path = PUBLIC,
) -> Path:
    method = settings_for(memory, tokenizer, memory_tokens, embedding_backend)
    encoder = None
    if tokenizer:
        from tokenizers import Tokenizer

        encoder = Tokenizer.from_file(str(tokenizer))
        encoder.no_padding()
        encoder.no_truncation()
    plan = json.loads(manifest.read_text(encoding="utf-8"))
    run = resume_dir or (
        output
        / plan["task"]
        / memory
        / f"seed-{plan['seed']}"
        / f"locomo-{plan['history']}-{time.time_ns()}"
    )
    run.mkdir(parents=True, exist_ok=resume_dir is not None)
    config = dict(model=model, effort=effort, executable=executable, timeout=timeout)
    settings = dict(
        memory=memory,
        judge=judge,
        judge_model=JUDGE_MODEL if judge else None,
        tokenizer=str(tokenizer) if tokenizer else None,
    )
    questions = manifest.with_name("questions.jsonl")
    spec = {**plan, **config, **settings, **method}
    completed = load_completed(run, spec, questions, resume_dir is not None)
    if completed is None:
        return run
    checkpoints = run / "checkpoints" if resume_dir is not None else None
    total_events = len(plan["events"])
    print(f"Run: {run} | saved events {len(completed)}/{total_events}", flush=True)
    if progress:
        progress(len(completed), total_events, "Ready", (item["record"] for item in completed))

    predictions = run / "predictions.jsonl"
    rewards = []
    qa_rewards = []
    costs = []
    with (
        online_judge(questions, judge_slots=judge_slots, global_pause=global_pause)
        if judge
        else nullcontext() as grade,
        open_memory(
            memory, run, completed, encoder, embedding_backend, memory_slots, plan, data
        ) as bank,
        (run / "scored.jsonl").open("w", encoding="utf-8") if judge else nullcontext() as scored,
        (run / "events.jsonl").open("w", encoding="utf-8") as log,
        predictions.open("w", encoding="utf-8") as answers,
    ):

        def publish(record):
            kind = record["kind"]
            if kind == "qa" and judge:
                qa_rewards.append(record["reward"])
            elif kind == "execution":
                rewards.append(record["reward"])
            costs.append({"kind": kind, "cost": record["cost"]})
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)

        # Recreate JSONL views from committed events. OSS needs no append support.
        for item in completed:
            record = item["record"]
            if record["kind"] == "qa":
                prediction = dict(qa_id=record["qa_id"], predicted_answer=record["cli"]["result"])
                print(json.dumps(prediction, ensure_ascii=False), file=answers)
                if judge:
                    print(json.dumps(item["score"], ensure_ascii=False), file=scored)
            publish(record)

        prior_wall = completed[-1]["wall_s"] if completed else 0.0
        stream_started = time.monotonic() - prior_wall
        for position in range(len(completed), total_events):
            event = plan["events"][position]
            if global_pause is not None and global_pause.is_set():
                raise StreamPaused
            stage = partial(
                _run_stage,
                position=position,
                total_events=total_events,
                progress=progress,
                retries=retries,
                global_pause=global_pause,
            )
            current = _Event(position, event, checkpoints, stage)
            recall = partial(current.recall, bank=bank, encoder=encoder, budget=memory_tokens)
            skills_dir = getattr(bank, "skills_dir", None)
            if skills_dir is not None:
                recall = None
            current.prepare(
                recall,
                {**config, "skills_dir": skills_dir}
                if skills_dir is not None and current.kind == "execution"
                else config,
                controller,
                run,
                grade,
                answers,
                persist=memory != "none",
                first=position == len(completed),
            )
            stream_started -= current.carried_s
            record = current.record
            kind = event["kind"]
            if kind == "qa":
                if grade:
                    print(json.dumps(current.score, ensure_ascii=False), file=scored, flush=True)
                result = f"reward={record['reward']:g}" if judge else "ungraded"
                print(f"QA {event['qa_id']} | {result}", flush=True)
            current.commit(bank, stream_started)
            publish(record)
            if checkpoints:
                print(
                    f"[{memory}/{plan['task']}/seed-{plan['seed']}/locomo-{plan['history']}] "
                    f"{position + 1}/{total_events} {kind}",
                    flush=True,
                )
            if progress:
                progress(position + 1, total_events, "Saved", [record])

        wall_elapsed = time.monotonic() - stream_started
    report = summarize(costs)
    report["wall_elapsed_s"] = round(wall_elapsed, 6)
    report["qa_correct"] = qa_rewards.count(1) if judge else None
    report["execution_successes"] = rewards.count(1)
    (run / "cost.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Cost: {run / 'cost.json'}")
    total = report["total"]
    if total:
        print(
            f"Stream: {wall_elapsed:.2f}s | agent tokens={total['agent_tokens']} | "
            f"memory LLM tokens={total['memory_llm_tokens']} | "
            f"embedding tokens={total['embedding_tokens']} | rerank tokens={total['rerank_tokens']} | "
            f"judge calls={total['judge_calls']}"
        )
    print(f"Execution successes: {rewards.count(1)}/{len(rewards)}")
    if judge:
        print(f"LoCoMo correct: {qa_rewards.count(1)}/{len(qa_rewards)}")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--memory", required=True, choices=MEMORIES)
    parser.add_argument("--memory-tokens", type=int, default=DEFAULT_BUDGET)
    parser.add_argument("--embedding-backend", choices=retrieval.ENDPOINTS, default="local")
    parser.add_argument("--output", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--claude", default="claude")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--judge", action="store_true", help="Grade each QA before the next event")
    parser.add_argument("--data", type=Path, default=PUBLIC)
    parser.add_argument("--tokenizer", type=Path, help="Local tokenizer.json for memory payloads")
    parser.add_argument("--resume-dir", type=Path, help="Fixed directory for a resumable run")
    parser.add_argument("--retries", type=int, default=5, help="Extra attempts per failed stage")
    args = parser.parse_args()
    if args.retries < 0:
        parser.error("--retries must be nonnegative")
    run_stream(
        args.manifest,
        args.output,
        Controller(args.url),
        model=args.model,
        memory=args.memory,
        effort=args.effort,
        executable=args.claude,
        timeout=args.timeout,
        judge=args.judge,
        tokenizer=args.tokenizer,
        data=args.data,
        memory_tokens=args.memory_tokens,
        embedding_backend=args.embedding_backend,
        resume_dir=args.resume_dir,
        retries=args.retries,
    )


if __name__ == "__main__":
    main()
