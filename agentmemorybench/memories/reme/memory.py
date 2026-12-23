"""B8. ReMe Auto Memory + session-boundary Auto Dream + hybrid Search.

Configured memory model for every LLM call, local BGE-M3 for vectors.
"""

import asyncio
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from ... import siliconflow
from ...services import MEMORY, thinking_off
from ..base import MemoryItem, MemoryUsage, _add
from ..metering import meter_async
from ..retrieval import ENDPOINTS, history_text
from ..retrieval import MODEL as EMBEDDING
from ..timeline import timeline

MODEL = MEMORY.get("model", siliconflow.DEFAULT_AGENT_MODEL)
PROTOCOL = "reme-0f2f673-session-dream-v5"
TOP_K = 5
PHASE_FIELDS = (
    "auto_memory_calls",
    "auto_memory_tokens",
    "auto_memory_elapsed_s",
    "auto_memory_runs",
    "auto_dream_calls",
    "auto_dream_tokens",
    "auto_dream_elapsed_s",
    "auto_dream_runs",
    "daily_created",
    "daily_updated",
    "digest_created",
    "digest_updated",
)


def messages_for(event, clock):
    stamp, turns = clock

    def message(name, text, ms):
        return dict(
            name=name,
            role="user",
            content=text,
            created_at=datetime.fromtimestamp(ms / 1000, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
        )

    if turns:
        return [message(t["sender_name"], t["content"], t["timestamp"]) for t in turns]
    label = f"{event.task} {event.kind}"
    if event.feedback is not None:
        label += f" feedback={event.feedback:g}"
    # The native history formatter drops structured tool results.
    return [message("observer", f"[{label}]\n{history_text(event)}", stamp)]


def provider_parameters(kw, llm):
    """Translate AgentScope parameters for local vLLM and BGE."""
    if llm:
        # AgentScope appends a wall-clock hint overriding the historical event date.
        # Remove only standalone time hints, preserving mixed reminders and tool results.
        messages = []
        for msg in kw["messages"]:
            content = msg.get("content")
            if isinstance(content, list) and len(content) == 1 and content[0].get("type") == "text":
                content = content[0]["text"]
            if (
                msg["role"] == "user"
                and isinstance(content, str)
                and re.fullmatch(
                    r"<system-reminder>Treat the following as the ground truth[^<]+"
                    r"<current-time>[^<]+</current-time>\s*<timezone>[^<]+</timezone>\s*</system-reminder>",
                    content.strip(),
                )
            ):
                continue
            messages.append({**msg, "content": content} if content is not None else msg)
        kw["messages"] = messages
        kw.pop("reasoning_effort", None)
        kw["extra_body"] = thinking_off(MEMORY.get("provider", "vllm"))
        kw["max_tokens"] = kw.pop("max_completion_tokens", 4096)
    else:
        kw["encoding_format"] = "float"


def validate_reply(answer, job=None):
    choice = answer.choices[0]
    message = choice.message
    if not message.tool_calls and not (message.content or "").strip():
        raise RuntimeError(
            f"ReMe empty reply without tool calls (finish={choice.finish_reason}, "
            f"output_tokens={answer.usage.completion_tokens if answer.usage else None}, "
            f"reasoning_chars={len(getattr(message, 'reasoning', None) or getattr(message, 'reasoning_content', None) or '')}, "
            f"extra_fields={sorted(message.model_extra or {})})"
        )

    # AutoDream occasionally stops just after closing its units array.
    if job == "auto_dream" and choice.finish_reason == "stop" and not message.tool_calls:
        text = message.content.strip()
        if text.startswith('{"units"') and text.endswith("]"):
            try:
                obj = json.loads(text + "}")
            except json.JSONDecodeError:
                return  # Leave other malformed replies to ReMe's native retry.
            if list(obj) == ["units"] and isinstance(obj["units"], list):
                message.content += "}"
                print("ReMe auto_dream repaired missing closing brace", file=sys.stderr)


class ReMe:
    def __init__(self, run, completed, slots, conversation, events, *, model=MODEL):
        self.model = model
        self._last_update = None
        self.clock = timeline(conversation, events)
        self.boundaries = {
            i
            for i, (prev, nxt) in enumerate(zip(events, events[1:]))
            if nxt["kind"] == "session" or prev.get("source_session") != nxt.get("source_session")
        }
        self.boundaries.add(len(events) - 1)
        self.store = run / "memory"
        self.store.mkdir(exist_ok=True)
        self.slots = slots
        self.key = siliconflow.api_key("ReMe")
        self.loop = asyncio.Runner()
        self._open(completed)

    def _open(self, completed):
        from reme import Application
        from reme.config import resolve_app_config

        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name) / "workspace"
        if completed:
            with ZipFile(self.store / f"slot-{completed % 2}.zip") as z:
                if int(z.read("completed")) != completed:
                    raise ValueError("ReMe snapshot does not match completed events")
                # ReMe compares exact mtimes against its dream and search catalogs.
                mtimes = json.loads(z.read("mtimes.json"))
                for name in z.namelist():
                    if name in {"completed", "mtimes.json"}:
                        continue
                    path = z.extract(name, self.root)
                    if name in mtimes:
                        stamp = mtimes[name]
                        os.utime(path, ns=(stamp, stamp))
        cfg = resolve_app_config(
            workspace_dir=str(self.root),
            enable_logo=False,
            log_to_console=False,
            log_to_file=False,
            components=dict(
                agent_wrapper=dict(default=dict(model_config=dict(max_retries=0))),
                as_llm=dict(
                    default=dict(
                        model=self.model,
                        credential=dict(
                            api_key=self.key, base_url=MEMORY.get("base_url", siliconflow.LOCAL_URL)
                        ),
                        stream=False,
                        max_retries=0,
                        parameters=dict(max_tokens=4096, temperature=0, thinking_enable=False),
                    )
                ),
                as_embedding=dict(
                    default=dict(
                        backend="openai",
                        model=EMBEDDING,
                        dimensions=1024,
                        credential=dict(api_key="local", base_url=ENDPOINTS["local"]),
                    )
                ),
                embedding_store=dict(
                    default=dict(
                        backend="local", as_embedding="default", max_batch_size=8, max_retries=1
                    )
                ),
                file_store=dict(default=dict(embedding_store="default")),
            ),
        )
        # Run the upstream initial file scan synchronously. No cron or watchers.
        jobs = cfg["jobs"]
        cfg["jobs"] = {k: j for k, j in jobs.items() if j["backend"] == "base"}
        index = jobs["index_update_loop"]
        cfg["jobs"]["sync"] = {**index, "backend": "base", "steps": index["steps"][:1]}
        self.app = Application(**cfg)
        self.loop.run(self.app.start())
        for kind in ("as_llm", "as_embedding"):
            component = self.app.context.components[kind]["default"]
            component.initialize_model()
            client = component.model.client
            client.max_retries = 0
            client.timeout = MEMORY.get("timeout", 110) if kind == "as_llm" else 110
            llm = kind == "as_llm"
            resource = client.chat.completions if llm else client.embeddings
            meter_async(
                self,
                resource,
                llm=llm,
                configure=provider_parameters,
                validate=(lambda answer: validate_reply(answer, self._job_name)) if llm else None,
            )

    def _job(self, name, **kwargs):
        self._job_name = name
        self.failure = None
        result = self.loop.run(self.app.run_job(name, **kwargs))
        if self.failure:
            siliconflow.check_account_error(self.failure, "ReMe")
            raise self.failure
        if not result.success:
            raise RuntimeError(f"ReMe {name}: {str(result.answer)[:250]}")
        return result.metadata

    def search(self, query, *, usage):
        from reme.utils.documents.link_expansion import render_expansion_lines

        self.usage = usage
        data = self._job("search", query=query.text, limit=TOP_K)
        return [
            MemoryItem(
                "\n".join(
                    [c["text"], *render_expansion_lines(data["link_expansion"].get(c["path"], {}))]
                ),
                score=c["scores"].get("score"),
            )
            for c in data["results"]
        ]

    def _timed_job(self, name, **kwargs):
        # The provider meter writes to self.usage. Charge retries to the same event.
        total = self.usage
        self.usage = part = MemoryUsage()
        self.metrics[name + "_runs"] += 1
        start = time.monotonic()
        try:
            return self._job(name, **kwargs)
        finally:
            self.usage = total
            self.metrics[name + "_elapsed_s"] += time.monotonic() - start
            self.metrics[name + "_calls"] += part.llm_calls
            tokens = _add(part.llm_input_tokens, part.llm_output_tokens)
            self.metrics[name + "_tokens"] = _add(self.metrics[name + "_tokens"], tokens)
            for field in (
                "llm_calls",
                "llm_input_tokens",
                "llm_output_tokens",
                "embedding_calls",
                "embedding_tokens",
            ):
                setattr(total, field, _add(getattr(total, field), getattr(part, field)))

    def update(self, event, *, usage):
        if self._last_update is not usage:
            self._last_update = usage
            self.metrics = dict.fromkeys(PHASE_FIELDS, 0)
        self.usage = usage
        i = event.position
        messages = messages_for(event, self.clock[i])
        day = messages[0]["created_at"][:10]
        try:
            card = self._timed_job(
                "auto_memory", session_id=f"event-{i}", date=day, messages=messages
            )
            self.metrics["daily_created"] = int(card["modified"] and card["created"])
            self.metrics["daily_updated"] = int(card["modified"] and not card["created"])
            if i in self.boundaries:
                dream = self._timed_job("auto_dream", date=day)["dream"]
                self.metrics["digest_created"] = len(dream["nodes_created"])
                self.metrics["digest_updated"] = len(dream["nodes_updated"])
            self._job("sync")
            usage.actual_writes = (
                int(card["modified"])
                + self.metrics["digest_created"]
                + self.metrics["digest_updated"]
            )
            start = time.monotonic()
            self._snapshot(i + 1)
            usage.snapshot_elapsed_s = time.monotonic() - start
            return self.metrics
        except Exception:
            self._shutdown()
            self._open(i)
            raise

    def _snapshot(self, completed):
        archive = self.root.parent / "state.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            z.writestr("completed", str(completed))
            mtimes = {}
            for p in self.root.rglob("*"):
                name = p.relative_to(self.root)
                if not p.is_file() or name.parts[0] == "mem_session":
                    continue
                if name.parts[0] in {"daily", "digest"}:
                    mtimes[name.as_posix()] = p.stat().st_mtime_ns
                z.write(p, name)
            z.writestr("mtimes.json", json.dumps(mtimes))
        shutil.copyfile(archive, self.store / f"slot-{completed % 2}.zip")

    def _shutdown(self):
        self.loop.run(self.app.close())
        self.tmp.cleanup()

    def close(self):
        self._shutdown()
        self.loop.close()
