"""B8. ReMe Auto Memory + session-boundary Auto Dream + hybrid Search.

SiliconFlow Qwen3-14B for every LLM call, local BGE-M3 for vectors.
"""

import asyncio
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from ... import siliconflow
from ..base import MemoryItem
from ..everos.memory import timeline
from ..retrieval import ENDPOINTS, MODEL as EMBEDDING, history_text

MODEL = "Qwen/Qwen3-14B"
PROTOCOL = "reme-0f2f673-session-dream-v2"
TOP_K = 5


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


class ReMe:
    def __init__(self, run, completed, slots, conversation, events):
        self.clock = timeline(conversation, events)
        self.boundaries = {i - 1 for i, e in enumerate(events) if i and e["kind"] == "session"}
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
                        model=MODEL,
                        credential=dict(api_key=self.key, base_url=siliconflow.BASE_URL),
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
            client.timeout = 110
            self._meter(
                client.chat.completions if kind == "as_llm" else client.embeddings, kind == "as_llm"
            )

    def _meter(self, resource, llm):
        create = resource.create

        async def counted(**kw):
            if llm:
                kw.pop("reasoning_effort", None)
                kw["extra_body"] = {"enable_thinking": False}
                kw["max_tokens"] = kw.pop("max_completion_tokens", 4096)
                if self.slots is not None:
                    while not self.slots.acquire(False):
                        await asyncio.sleep(0.05)
            else:
                kw["encoding_format"] = "float"
            try:
                if self.failure:
                    raise self.failure
                result = await create(**kw)
            except Exception as exc:
                self.failure = exc
                raise
            finally:
                if llm and self.slots is not None:
                    self.slots.release()
            u = result.usage
            if llm:
                self.usage.add_llm(
                    u.prompt_tokens if u else None, u.completion_tokens if u else None
                )
            else:
                self.usage.add_embedding(u.prompt_tokens if u else None)
            return result

        resource.create = counted

    def _job(self, name, **kwargs):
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

    def update(self, event, *, usage):
        self.usage = usage
        i = event.position
        messages = messages_for(event, self.clock[i])
        day = messages[0]["created_at"][:10]
        try:
            card = self._job("auto_memory", session_id=f"event-{i}", date=day, messages=messages)
            writes = int(card["modified"])
            if i in self.boundaries:
                dream = self._job("auto_dream", date=day)["dream"]
                writes += len(dream["nodes_created"]) + len(dream["nodes_updated"])
            self._job("sync")
            usage.actual_writes = writes
            start = time.monotonic()
            self._snapshot(i + 1)
            usage.snapshot_elapsed_s = time.monotonic() - start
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
