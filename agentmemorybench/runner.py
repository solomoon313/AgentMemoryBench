"""Run a frozen mixed stream with synchronous per-question LoCoMo grading."""

import argparse
import json
import os
import time
from collections.abc import Callable
from contextlib import closing, nullcontext
from hashlib import sha256
from pathlib import Path

from .agents.claude_code import check_result, run_claude, run_episode
from .environments import Controller
from .environments.controller import DEFAULT_URL
from .environments.session import tool_observations
from .evaluation.efficiency import event_cost, summarize
from .evaluation.locomo import MODEL as JUDGE_MODEL
from .evaluation.locomo import JudgePaused, online_judge, siliconflow_api_key
from .memories import retrieval
from .memories.mem0 import memory as mem0
from .memories.base import Memory, MemoryEvent, MemoryItem, MemoryQuery, MemoryUsage
from .memories.chunk_rag.memory import CHUNK_TOKENS, ChunkRAG
from .memories.no_memory.memory import NoMemory
from .memories.streamicl.memory import StreamICL

RETRIEVERS = {"streamicl": StreamICL, "chunk-rag": ChunkRAG}
MEMORIES = ("none", *RETRIEVERS, "mem0")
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
) -> Path:
    if memory not in MEMORIES:
        raise ValueError(f"Unknown memory method {memory!r}. Available: {MEMORIES}")
    if memory != "none" and (not tokenizer or memory_tokens < 1):
        raise ValueError("Retrieval requires --tokenizer and positive --memory-tokens")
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
    bank: Memory = NoMemory()
    if memory != "none":
        if memory == "mem0":
            if embedding_backend != "local":
                raise ValueError("Mem0 requires local BGE-M3")
            settings["mem0"] = dict(
                version="2.2.1",
                extractor=mem0.MODEL,
                temperature=0,
                enable_thinking=False,
                reranker=mem0.RERANK_MODEL,
                pair_tokens=1024,
                threshold=0.0,
                bge_tokenizer=os.getenv("AMB_BGE_TOKENIZER"),
            )
        else:
            bank = RETRIEVERS[memory](encoder, embedding_backend)
        settings["retrieval"] = dict(
            embedding_model=retrieval.MODEL,
            embedding_backend=embedding_backend,
            top_k=mem0.TOP_K if memory == "mem0" else bank.top_k,
            write_policy="sessions_and_full_success" if memory == "streamicl" else "all",
            truncation_policy="ranked_whole_items",
            memory_tokens=memory_tokens,
            chunk_tokens=CHUNK_TOKENS if memory == "chunk-rag" else None,
            tokenizer_sha256=sha256(tokenizer.read_bytes()).hexdigest(),
        )
    questions = manifest.with_name("questions.jsonl")
    saved = run / "manifest.json"
    spec = {**plan, **config, **settings}
    checkpoints = run / "checkpoints"
    completed = []
    if resume_dir is not None:
        if judge:
            spec["references_sha256"] = sha256(questions.read_bytes()).hexdigest()
        if saved.exists():
            if json.loads(saved.read_text(encoding="utf-8")) != spec:
                raise ValueError(f"Different plan or run settings in {run}")
            if (run / "cost.json").exists():
                print(f"Already complete: {run}", flush=True)
                return run
        checkpoints.mkdir(exist_ok=True)
        for i, path in enumerate(sorted(checkpoints.glob("*.done.json"))):
            item = json.loads(path.read_text(encoding="utf-8"))
            if item["record"]["position"] != i:
                raise ValueError(f"Missing checkpoint at position {i} in {run}")
            if isinstance(bank, retrieval.RetrievalMemory):
                bank.entries.extend(item.pop("entries"))
            completed.append(item)
    if not saved.exists():
        saved.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    total_events = len(plan["events"])
    print(f"Run: {run} | saved events {len(completed)}/{total_events}", flush=True)
    if progress:
        progress(len(completed), total_events, "Ready", (item["record"] for item in completed))

    def stage(label, operation, *args, finish_current=False, **kwargs):
        if progress:
            progress(position, total_events, label)
        for attempt in range(retries + 1):
            if (
                global_pause is not None
                and global_pause.is_set()
                and (attempt or not finish_current)
            ):
                raise StreamPaused
            try:
                return operation(*args, **kwargs)
            except (JudgePaused, ValueError, TypeError, KeyError, FileNotFoundError):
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
                for key in ("SILICONFLOW_API_KEY", "MEM0_SILICONFLOW_API_KEY", "ANTHROPIC_API_KEY"):
                    if secret := os.getenv(key):
                        detail = detail.replace(secret, "[redacted]")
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

    predictions = run / "predictions.jsonl"
    rewards = []
    qa_rewards = []
    costs = []
    if memory in RETRIEVERS and embedding_backend == "siliconflow":
        os.environ["SILICONFLOW_API_KEY"] = siliconflow_api_key()
    with (
        online_judge(questions, judge_slots=judge_slots, global_pause=global_pause)
        if judge
        else nullcontext() as grade,
        closing(mem0.Mem0(run, len(completed), judge_slots))
        if memory == "mem0"
        else nullcontext(bank) as bank,
        (run / "scored.jsonl").open("w", encoding="utf-8") if judge else nullcontext() as scored,
        (run / "events.jsonl").open("w", encoding="utf-8") as log,
        predictions.open("w", encoding="utf-8") as answers,
    ):
        # Recreate the JSONL views from closed checkpoint files. OSS needs no append support.
        prior_wall = 0.0
        for item in completed:
            record = item["record"]
            prior_wall = item["wall_s"]
            kind = record["kind"]
            if kind == "qa":
                prediction = dict(qa_id=record["qa_id"], predicted_answer=record["cli"]["result"])
                print(json.dumps(prediction, ensure_ascii=False), file=answers)
                if judge:
                    print(json.dumps(item["score"], ensure_ascii=False), file=scored)
                    qa_rewards.append(record["reward"])
            elif kind == "execution":
                rewards.append(record["reward"])
            costs.append({"kind": kind, "cost": record["cost"]})
            print(json.dumps(record, ensure_ascii=False), file=log)
        stream_started = time.monotonic() - prior_wall
        for position, event in enumerate(plan["events"]):
            if position < len(completed):
                continue
            if global_pause is not None and global_pause.is_set():
                raise StreamPaused
            kind = event["kind"]
            task = event.get("task", "locomo")
            record = {"position": position, "kind": kind, "read_positions": []}
            cli = None
            row = None
            search, update = MemoryUsage(), MemoryUsage()
            grading = dict(judge_calls=0, judge_input_tokens=0, judge_output_tokens=0)
            started = time.monotonic()

            def recall(text: str) -> str:
                before = time.monotonic()
                items = bank.search(MemoryQuery(position, task, text), usage=search)
                record["search_elapsed_s"] = round(time.monotonic() - before, 6)
                return pack_memory(items, encoder, memory_tokens, record)

            # Embedding an update can fail after a target has already been scored.
            ready = checkpoints / f"{position:06d}.ready.json"
            save_update = resume_dir is not None and memory != "none" and kind != "session"
            restored = save_update and ready.exists()
            if restored:
                state = json.loads(ready.read_text(encoding="utf-8"))
                record, cli, messages = state["record"], state["cli"], state["messages"]
                search = MemoryUsage(**state["search"])
                row, grading = state["score"], state["grading"]
                started -= state["elapsed_s"]
                stream_started -= state["elapsed_s"]
                if kind == "qa":
                    prediction = dict(qa_id=event["qa_id"], predicted_answer=cli["result"])
                    print(json.dumps(prediction, ensure_ascii=False), file=answers, flush=True)
            elif kind == "session":
                record["session"] = event["session"]
                messages = [{"role": "user", "content": event["text"]}]
            elif kind == "qa":
                question = event["question"]
                pending = checkpoints / f"{position:06d}.answer.json"
                if resume_dir is not None and pending.exists():
                    answer = json.loads(pending.read_text(encoding="utf-8"))
                    record = answer["record"]
                    cli = record["cli"]
                    search = MemoryUsage(**answer["search"])
                    started -= answer["elapsed_s"]
                    stream_started -= answer["elapsed_s"]
                    print(f"Restored prediction: {event['qa_id']}", flush=True)
                else:
                    context = stage("QA search", recall, question)

                    def answer_qa():
                        result = run_claude(None, question=question, memory=context, **config)
                        check_result(result)
                        return result

                    cli = stage("QA answer", answer_qa)
                    record.update(qa_id=event["qa_id"], cli=cli)
                    if resume_dir is not None and judge:
                        answer = dict(
                            record=record, search=vars(search), elapsed_s=time.monotonic() - started
                        )
                        pending.write_text(json.dumps(answer, ensure_ascii=False), encoding="utf-8")
                prediction = dict(qa_id=event["qa_id"], predicted_answer=cli["result"])
                print(json.dumps(prediction, ensure_ascii=False), file=answers, flush=True)
                if grade:
                    grading_started = time.monotonic()
                    row = stage("QA judge", grade, prediction, usage=grading)
                    record["judge_elapsed_s"] = round(time.monotonic() - grading_started, 6)
                    record["reward"] = row["llm_score"]
                messages = [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": cli["result"]},
                ]
            elif kind == "execution":
                # A worker can finish before the runner saves its memory-update checkpoint.
                # Only look at the first unfinished event in this verified stream.
                trace = None
                if resume_dir is not None and position == len(completed):
                    for candidate in (run / "traces").glob(f"{task}-{event['index']}-*.json"):
                        previous = json.loads(candidate.read_text(encoding="utf-8"))
                        if "error" in previous or not previous.get("turns"):
                            continue
                        last = previous["turns"][-1].get("response", {})
                        if not last.get("finish"):
                            continue
                        if (
                            trace is not None
                            or previous["task"] != task
                            or previous["index"] != event["index"]
                            or previous["model"] != model
                            or previous["status"] != last["status"]
                            or previous["reward"] != last["reward"]
                        ):
                            raise ValueError(
                                f"Ambiguous or inconsistent terminal trace: {candidate}"
                            )
                        path, trace = candidate, previous
                if trace is None:
                    path = stage(
                        f"{task} #{event['index']}",
                        run_episode,
                        controller,
                        event["index"],
                        run / "traces",
                        task=task,
                        memory=recall,
                        **config,
                    )
                    trace = json.loads(path.read_text(encoding="utf-8"))
                else:
                    print(f"Restored terminal trace: {path.name}", flush=True)
                    record["restored_terminal_trace"] = True
                    started -= trace["elapsed_s"]
                    stream_started -= trace["elapsed_s"]
                    # Reconstruct recall metadata from the pre-event index. No agent or worker call.
                    stage("Recover search", recall, trace["initial"]["messages"][-1]["content"])
                    record["search_elapsed_s"] = None
                cli = trace["cli"]
                record.update(
                    task=task,
                    index=event["index"],
                    trace=path.relative_to(run).as_posix(),
                    status=trace.get("status"),
                    reward=trace["reward"],
                    actions=len(trace["turns"]),
                )
                messages = [trace["initial"]["messages"][-1]]
                for step, turn in enumerate(trace["turns"], 1):
                    # MCP can recover from a failed request and still reach a valid terminal
                    # score. Keep the attempt in the raw trace, not as a completed transition.
                    if "response" not in turn:
                        record.setdefault("missing_response_steps", []).append(step)
                        continue
                    messages.append(turn["action"])
                    if turn["action"].get("tool_calls"):
                        messages.extend(tool_observations(turn))
            else:
                raise ValueError(f"Unknown event kind {kind}")
            if save_update and not restored:
                state = dict(
                    record=record,
                    cli=cli,
                    messages=messages,
                    search=vars(search),
                    score=row,
                    grading=grading,
                    elapsed_s=time.monotonic() - started,
                )
                ready.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
            if kind == "qa":
                if grade:
                    qa_rewards.append(record["reward"])
                    print(json.dumps(row, ensure_ascii=False), file=scored, flush=True)
                    print(f"QA {event['qa_id']} | reward={record['reward']:g}", flush=True)
                else:
                    print(f"QA {event['qa_id']} | ungraded", flush=True)
            elif kind == "execution":
                rewards.append(record["reward"])
            observation = MemoryEvent(position, task, kind, messages, feedback=record.get("reward"))
            before = time.monotonic()
            stage(f"{kind} write", bank.update, observation, usage=update, finish_current=True)
            record["update_elapsed_s"] = round(time.monotonic() - before, 6)
            record["written"] = (
                bool(update.actual_writes) if update.actual_writes is not None else None
            )
            record["elapsed_s"] = round(time.monotonic() - started, 6)
            record["cost"] = event_cost(record, cli, search, update, grading)
            if resume_dir is not None:
                item = dict(record=record, score=row, wall_s=time.monotonic() - stream_started)
                if isinstance(bank, retrieval.RetrievalMemory):
                    item["entries"] = (
                        bank.entries[-update.actual_writes :] if update.actual_writes else []
                    )
                (checkpoints / f"{position:06d}.done.json").write_text(
                    json.dumps(item, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"[{memory}/{plan['task']}/seed-{plan['seed']}/locomo-{plan['history']}] "
                    f"{position + 1}/{len(plan['events'])} {kind}",
                    flush=True,
                )
            costs.append({"kind": kind, "cost": record["cost"]})
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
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
            f"embedding tokens={total['embedding_tokens']} | judge calls={total['judge_calls']}"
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
        memory_tokens=args.memory_tokens,
        embedding_backend=args.embedding_backend,
        resume_dir=args.resume_dir,
        retries=args.retries,
    )


if __name__ == "__main__":
    main()
