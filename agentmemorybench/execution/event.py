"""Prepare, score and commit one online event."""

import json
import time

from ..agents.claude_code import check_result, run_claude, run_episode
from ..environments.session import tool_observations
from ..evaluation.efficiency import event_cost
from ..memories import retrieval
from ..memories.base import MemoryEvent, MemoryQuery, MemoryUsage
from ..memories.budget import pack_memory
from ..tracing.episode import original_request, terminal_trace, worker_turns


class Event:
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
                        None,
                        question=question,
                        memory=memory,
                        trace=trace,
                        native_log=path.with_suffix(".jsonl") if self.native else None,
                        **config,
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
        self.run = run
        self.native = "skills_dir" in config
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
            self.position,
            self.task,
            self.kind,
            self.messages,
            feedback=self.record.get("reward"),
            injected_chars=self.record.get("injected_chars", 0),
            native_log=(self.run / self.record["trace"]).with_suffix(".jsonl")
            if self.native
            else None,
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
        self.record["cost"] = event_cost(
            self.record,
            self.cli,
            self.search,
            update,
            self.grading,
            self.run / self.record["trace"] if "trace" in self.record else None,
        )
        if self.checkpoints:
            item = dict(
                record=self.record, score=self.score, wall_s=time.monotonic() - stream_started
            )
            if isinstance(bank, retrieval.RetrievalMemory):
                item.update(bank.checkpoint(observation, update))
            path = self.checkpoints / f"{self.position:06d}.done.json"
            path.write_text(json.dumps(item, ensure_ascii=False), encoding="utf-8")
