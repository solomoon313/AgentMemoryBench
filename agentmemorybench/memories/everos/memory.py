"""B4. One local EverOS 1.8.0 application per stream, with named personal profiles."""

import asyncio
import gc
import os
import shutil
import sqlite3
import time
from contextlib import closing
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from zipfile import ZIP_DEFLATED, ZipFile

from ... import siliconflow
from .. import retrieval
from ..base import MemoryEvent, MemoryItem, MemoryQuery, MemoryUsage

TOP_K = 10
PROTOCOL = "personal-named-union-v1"
SCOPE = dict(app_id="amb", project_id="stream")


def timeline(conversation, events):
    """Use the visible session clock, with 1 ms per turn and 1 s per later event."""
    sessions = {s["session_index"]: s for s in conversation["sessions"]}
    clock = []
    for i, event in enumerate(events):
        if event["kind"] == "session":
            raw = sessions[event["session"]]
            stamp = raw["date_time"]
            text = "\n".join([stamp, *(f"{m['speaker']}: {m['text']}" for m in raw["messages"])])
            if text != event["text"]:
                raise ValueError("EverOS dialogue differs from the frozen plan")
            date = datetime.strptime(stamp, "%I:%M %p on %d %B, %Y").replace(tzinfo=timezone.utc)
            base = int(date.timestamp() * 1000)
            if clock and base <= clock[-1][0] + len(clock[-1][1]):
                raise ValueError("Overlapping LoCoMo session clocks")
            anchor = i
            turns = [
                dict(
                    sender_id=m["speaker"].lower(),
                    sender_name=m["speaker"],
                    role="user",
                    timestamp=base + j,
                    content=m["text"],
                )
                for j, m in enumerate(raw["messages"])
            ]
            clock.append((base, turns))
        else:
            clock.append((base + (i - anchor) * 1000, []))
    return clock


def candidates(owners, results):
    """Collapse identical owner copies before applying a single cross-encoder."""
    profiles, episodes = [], {}
    for owner, data in zip(owners, results, strict=True):
        for row in data.get("profiles") or []:
            profile = row["profile_data"]
            lines = [
                item["description"]
                for item in profile.get("explicit_info") or []
                if item.get("description")
            ]
            lines.extend(
                item["trait"] for item in profile.get("implicit_traits") or [] if item.get("trait")
            )
            summary = profile.get("summary")
            if summary and summary != "(no summary)" and summary not in lines:
                lines.insert(0, summary)
            if lines:
                profiles.append(MemoryItem(f"[Profile: {owner}]\n" + "\n".join(lines)))
        for row in data["episodes"]:
            sid, text = row["session_id"], row["episode"]
            episodes[sid, text] = row
    return profiles, list(episodes.values())


class EverOS:
    def __init__(self, run, completed, slots, conversation, events):
        import httpx

        self.owners = [
            conversation["speaker_a"].lower(),
            conversation["speaker_b"].lower(),
            "observer",
        ]
        self.clock = timeline(conversation, events)
        self.store = run / "memory"
        self.store.mkdir(exist_ok=True)
        self.slots = slots if slots is not None else BoundedSemaphore(1)
        self.key = siliconflow.api_key("EverOS")
        self.reranker = httpx.Client(timeout=90, trust_env=False)
        self.loop = asyncio.Runner()
        self.usage = MemoryUsage()
        self.failure = None
        self._open(completed)

    def _open(self, completed):
        import everos

        self.tmp = TemporaryDirectory()
        self.root = Path(self.tmp.name) / "store"
        self.root.mkdir()
        if completed:
            with ZipFile(self.store / f"slot-{completed % 2}.zip") as archive:
                if int(archive.read("completed")) != completed:
                    raise ValueError("EverOS snapshot does not match completed events")
                archive.extractall(self.root)
        shutil.copyfile(Path(__file__).with_name("settings.toml"), self.root / "everos.toml")
        shutil.copyfile(
            Path(everos.__file__).parent / "config/default_ome.toml", self.root / "ome.toml"
        )
        self.failure = None
        self.loop.run(self._start())

    async def _start(self):
        import httpx
        from everos.config.settings import Settings
        from everos.entrypoints.api.app import create_app
        from everos.service.bootstrap import build_application, build_providers
        from pydantic import SecretStr

        previous = os.environ.get("EVEROS_ROOT")
        os.environ["EVEROS_ROOT"] = str(self.root)
        try:
            settings = Settings()
            settings.llm.api_key = SecretStr(self.key)
            providers = build_providers(settings)
            self.app = build_application(settings, providers=providers)
        finally:
            if previous is None:
                del os.environ["EVEROS_ROOT"]
            else:
                os.environ["EVEROS_ROOT"] = previous
        # EverOS shares clients between tasks. Instrument each instance once.
        clients = {getattr(providers.llms, field.name)._client for field in fields(providers.llms)}
        for client in clients:
            self._meter(
                client.chat.completions,
                llm=True,
                language=client is providers.llms.language._client,
            )
        if providers.embedding is None:
            raise RuntimeError("EverOS requires a working BGE-M3 service")
        self._meter(providers.embedding._client.embeddings, llm=False)
        self.clients = [*clients, providers.embedding._client]
        await self.app.start()
        # 1.8.0 creates a short-lived embedding probe client. Finalize it on its own loop.
        gc.collect()
        await asyncio.sleep(0)
        self.api = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(application=self.app)),
            base_url="http://localhost/api/v2/memory/",
        )
        if not self.app._admin.embedding_probed():
            await self.api.aclose()
            await self.app.aclose()
            for client in self.clients:
                await client.close()
            raise RuntimeError("EverOS embedding check failed. Check BGE-M3 base64 support.")

    def _meter(self, resource, *, llm, language=False):
        from openai import APITimeoutError

        original = resource.create

        async def counted(**kwargs):
            slots = self.slots if llm else None
            if slots is not None:
                while not slots.acquire(False):
                    await asyncio.sleep(0.05)
            try:
                if self.failure:
                    raise self.failure
                answer = await original(**kwargs)
            except Exception as exc:
                # Some background strategies consume provider exceptions.
                # EverOS can infer language in the episode stage after a language timeout.
                if not (language and isinstance(exc, APITimeoutError)):
                    self.failure = exc
                raise
            finally:
                if slots is not None:
                    slots.release()
            usage = answer.usage
            if llm:
                self.usage.add_llm(
                    usage.prompt_tokens if usage else None,
                    usage.completion_tokens if usage else None,
                )
            else:
                self.usage.add_embedding(usage.prompt_tokens if usage else None)
            return answer

        resource.create = counted

    async def _call(self, endpoint, **payload):
        response = await self.api.post(endpoint, json={**SCOPE, **payload})
        if response.is_error:
            raise RuntimeError(
                f"EverOS {endpoint} HTTP {response.status_code}: {response.text[:240]}"
            )
        return response.json()["data"]

    async def _write(self, sid, messages):
        added = await self._call("add", session_id=sid, messages=messages, async_mode=False)
        if added["message_count"] != len(messages) or added["status"] not in (
            "accumulated",
            "extracted",
        ):
            raise RuntimeError(f"EverOS did not accept the full event: {added}")
        result = await self._call("flush", session_id=sid)
        if result["status"] not in ("extracted", "no_extraction"):
            raise RuntimeError(f"Unexpected EverOS flush: {result}")
        if await self.app.memory._extractions.drain(360) or not await self.app._engine.wait_idle(
            timeout=360
        ):
            raise RuntimeError("EverOS extraction did not finish")
        with closing(sqlite3.connect(self.root / ".index/sqlite/ome.db")) as db:
            failed = db.execute(
                "SELECT strategy_name FROM run_record WHERE status IN ('dead_letter','crashed') LIMIT 1"
            ).fetchone()
        if failed:
            raise RuntimeError(f"EverOS background strategy failed: {failed[0]}")
        cascade = self.app.ops._cascade
        await cascade.drain_fully()
        state = await cascade.queue_summary()
        if state.pending or state.failed_permanent:
            raise RuntimeError(f"EverOS index not ready: {state}")

    def _snapshot(self, completed):
        # No async jobs run between Runner.run calls. Back up SQLite through its
        # online API so committed pages in WAL are part of the snapshot.
        archive = self.root.parent / "state.zip"
        copy = self.root.parent / "copy.db"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
            z.writestr("completed", str(completed))
            for path in self.root.rglob("*"):
                name = path.relative_to(self.root)
                if not path.is_file() or name.parts[0] in (
                    ".tmp",
                    "completed",
                    "everos.toml",
                    "ome.toml",
                ):
                    continue
                if path.name.endswith((".lock", "-wal", "-shm", "-journal")):
                    continue
                if path.suffix == ".db":
                    with (
                        closing(sqlite3.connect(path)) as src,
                        closing(sqlite3.connect(copy)) as dst,
                    ):
                        src.backup(dst)
                    z.write(copy, name)
                else:
                    z.write(path, name)
        shutil.copyfile(archive, self.store / f"slot-{completed % 2}.zip")

    def update(self, event: MemoryEvent, *, usage: MemoryUsage):
        self.usage = usage
        stamp, messages = self.clock[event.position]
        if event.kind != "session":
            label = f"{event.task} {event.kind}"
            if event.feedback is not None:
                label += f" feedback={event.feedback:g}"
            messages = [
                dict(
                    sender_id="observer",
                    role="user",
                    timestamp=stamp,
                    content=f"[{label}]\n{retrieval.history_text(event)}",
                )
            ]
        sid = f"event-{event.position}"
        try:
            self.loop.run(self._write(sid, messages))
            if self.failure:
                raise self.failure
            with closing(sqlite3.connect(self.root / ".index/sqlite/system.db")) as db:
                usage.actual_writes = db.execute(
                    "SELECT count(*) FROM memcell WHERE session_id=?", (sid,)
                ).fetchone()[0]
            before = time.monotonic()
            self._snapshot(event.position + 1)
            usage.snapshot_elapsed_s = round(time.monotonic() - before, 6)
        except Exception as exc:
            cause = self.failure or exc
            self._shutdown()
            self._open(event.position)
            siliconflow.check_account_error(cause, "EverOS")
            raise cause

    def search(self, query: MemoryQuery, *, usage: MemoryUsage):
        self.usage = usage
        self.failure = None
        results = []
        for owner in self.owners:
            data = self.loop.run(
                self._call(
                    "search",
                    user_id=owner,
                    query=query.text,
                    method="hybrid",
                    top_k=TOP_K,
                    include_profile=True,
                )
            )
            if self.failure:
                raise self.failure
            results.append(data)
        profiles, hits = candidates(self.owners, results)
        if not hits:
            return profiles
        ranking = retrieval.rerank(self.reranker, query.text, [h["episode"] for h in hits], usage)
        for i, score in ranking[:TOP_K]:
            hit = hits[i]
            pos = int(hit["session_id"].removeprefix("event-"))
            date = hit["timestamp"][:10]
            profiles.append(MemoryItem(f"[Episode {date}]\n{hit['episode']}", (pos,), score))
        return profiles

    def _shutdown(self):
        self.loop.run(self.api.aclose())
        self.loop.run(self.app.aclose())
        for client in self.clients:
            self.loop.run(client.close())
        self.tmp.cleanup()

    def close(self):
        self._shutdown()
        self.loop.close()
        self.reranker.close()
