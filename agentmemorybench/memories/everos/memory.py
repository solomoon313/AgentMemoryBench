"""B4. One local EverOS 1.8.0 application per stream, with named personal profiles."""

import asyncio
import gc
import json
import os
import shutil
import sqlite3
import time
from collections import Counter
from contextlib import closing
from contextvars import ContextVar
from dataclasses import fields
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from zipfile import ZIP_DEFLATED, ZipFile

from ... import siliconflow
from ...services import MEMORY, thinking_off
from .. import retrieval
from ..base import MemoryEvent, MemoryItem, MemoryQuery, MemoryUsage
from ..metering import meter_async
from ..timeline import timeline

TOP_K = 10
PROTOCOL = "personal-named-union-v3" if MEMORY else "personal-named-union-local-profile-v2"
PROFILE_MODEL = MEMORY.get("model", "Qwen/Qwen3.8-27B")
SCOPE = dict(app_id="amb", project_id="stream")
ATOMIC_FIELDS = (
    "everos_atomic_fallback_calls",
    "everos_atomic_fallback_tokens",
    "everos_atomic_timeout_count",
)


def configure_llms(settings, key):
    from pydantic import SecretStr

    settings.llm.api_key = SecretStr(key)
    profile = settings.llm.profile
    if MEMORY:
        from ...services import EMBEDDING

        settings.embedding.base_url = EMBEDDING["base_url"]
        settings.embedding.model = EMBEDDING["model"]
        for target in (settings.llm, profile):
            target.model = MEMORY["model"]
            target.base_url = MEMORY["base_url"]
            target.api_key = SecretStr(key)
            target.extra = {"extra_body": thinking_off(MEMORY["provider"])}
        settings.llm.timeout_seconds = settings.llm.language.timeout_seconds = MEMORY["timeout"]
        profile.timeout_seconds = max(240, MEMORY["timeout"])
        return
    profile.model = PROFILE_MODEL
    profile.base_url = siliconflow.LOCAL_URL
    profile.api_key = SecretStr(os.getenv("EVEROS_PROFILE_VLLM_API_KEY", "").strip() or "local")
    profile.extra = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}


def install_profile_repair(profile):
    """EverOS 1.8 dates profile items during merge. The model cannot set that date."""
    from everalgo.user_memory.profile._replies import _UpdateOutput
    from everos.component.llm import openai_provider as provider
    from pydantic import ValidationError

    original = profile._attempt

    async def attempt(request, response_format, attempt):
        if response_format is not _UpdateOutput:
            return await original(request, response_format, attempt)
        completion = await profile._send(request)
        profile._observe(completion, attempt)
        text = provider._check_upstream(completion)
        try:
            return provider._validate(text, response_format)
        except provider._AttemptFailedError as exc:
            if not isinstance(exc.__cause__, ValidationError):
                raise
            indices = [
                e["loc"][1]
                for e in exc.__cause__.errors(include_input=False)
                if e["type"] == "extra_forbidden"
                and e["loc"][0] == "operations"
                and e["loc"][2:] in (
                    ("add", "data", "_EpisodeExplicitItem", "observed_at"),
                    ("update", "data", "_EpisodeExplicitItem", "observed_at"),
                )
            ]
            if not indices:
                raise
            reply = json.loads(text)
            count = 0
            for i in indices:
                op = reply["operations"][i]
                if op.get("type") == "explicit_info":
                    del op["data"]["observed_at"]
                    count += 1
            if not count:
                raise
            valid = provider._validate(json.dumps(reply, ensure_ascii=False), response_format)
            print(f"EverOS profile repair: removed {count} observed_at fields", flush=True)
            return valid

    profile._attempt = attempt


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
    def _install_atomic_recovery(self, provider):
        """Tag only atomic attempts. The SDK client can also serve unrelated tasks."""
        from everalgo.user_memory._replies import _AtomicFactsReply
        from everos.component.llm.openai_provider import _AttemptFailedError
        from openai import APITimeoutError

        current = ContextVar("atomic_attempt", default=None)
        original = provider._attempt
        api = provider._client.chat.completions
        send = api.create

        async def attempt(request, response_format, attempt):
            if response_format is not _AtomicFactsReply:
                return await original(request, response_format, attempt)
            replies = []
            token = current.set(replies)
            try:
                result = await original(request, response_format, attempt)
                self.atomic_retry = False
                return result
            except _AttemptFailedError as exc:
                if replies and exc.reason in ("cut_short", "invalid_reply"):
                    text = replies[0].choices[0].message.content or ""
                    grams = Counter(text[i : i + 32] for i in range(len(text) - 31))
                    if max(grams.values(), default=0) >= 32:
                        self.atomic_retry = True
                raise
            finally:
                current.reset(token)

        # Installed inside meter_async so a cached failure never counts as a send.
        async def create(**kwargs):
            replies = current.get()
            if replies is None:
                return await send(**kwargs)
            fallback = self.atomic_retry
            if fallback:
                kwargs["extra_body"] = dict(kwargs.get("extra_body") or {}, repetition_penalty=1.05)
                self.atomic_metrics["everos_atomic_fallback_calls"] += 1
                print("EverOS Atomic Facts retry repetition_penalty=1.05", flush=True)
            try:
                reply = await send(**kwargs)
            except APITimeoutError:
                self.atomic_metrics["everos_atomic_timeout_count"] += 1
                self.atomic_retry = True
                raise
            replies.append(reply)
            if fallback:
                self.atomic_metrics["everos_atomic_fallback_tokens"] += reply.usage.total_tokens
            return reply

        provider._attempt = attempt
        api.create = create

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

        previous = os.environ.get("EVEROS_ROOT")
        os.environ["EVEROS_ROOT"] = str(self.root)
        try:
            settings = Settings()
            configure_llms(settings, self.key)
            providers = build_providers(settings)
            install_profile_repair(providers.llms.profile)
            if MEMORY.get("provider") == "vllm":
                self._install_atomic_recovery(providers.llms.atomic_fact)
            self.profile_client = providers.llms.profile._client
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

        # EverOS falls back to the episode model after a language timeout.
        meter_async(self, resource, llm=llm, ignore=(APITimeoutError,) if language else ())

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
        # The outer write retry reuses usage but rebuilds providers from the snapshot.
        if getattr(self, "_atomic_usage", None) is not usage:
            self._atomic_usage = usage
            self.atomic_metrics = dict.fromkeys(ATOMIC_FIELDS, 0)
            self.atomic_retry = False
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
            return self.atomic_metrics
        except Exception as exc:
            from openai import APITimeoutError

            cause = self.failure or exc
            self._shutdown()
            self._open(event.position)
            if isinstance(cause, APITimeoutError):
                request = cause.request
                read = request.extensions.get("timeout", {}).get("read")
                raise RuntimeError(
                    f"EverOS request timed out: {request.url.host}{request.url.path} "
                    f"(read timeout={read}s, event={event.position})"
                ) from cause
            if (
                getattr(getattr(cause, "request", None), "url", None)
                and cause.request.url.host == "127.0.0.1"
            ):
                if getattr(cause, "status_code", None) in (401, 403):
                    raise siliconflow.AccountPaused(
                        "EverOS: local service rejected credentials"
                    ) from cause
            else:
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
        mode = os.getenv("AMB_EVEROS_REPLAY_CLOSE")
        if mode in ("1", "sqlite"):
            loop = self.loop.get_loop()
            pending = asyncio.all_tasks(loop)

            def retry_cancel():
                for task in pending:
                    if task.done() or not task.cancelling():
                        continue
                    name = task.get_coro().__qualname__
                    if mode == "1" or name.endswith("._terminate_graceful_close"):
                        print("REPLAY recancel", name, flush=True)
                        task.cancel()

            loop.call_later(10, retry_cancel)

        try:
            self.loop.close()
        finally:
            self.reranker.close()
