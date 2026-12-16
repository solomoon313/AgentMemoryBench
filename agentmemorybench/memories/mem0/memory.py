"""B3: Mem0 OSS 2.2.1, SiliconFlow Qwen3-14B, local BGE-M3 and BGE reranker.

One observer per isolated stream. Keep Mem0's extraction prompt and dense
Qdrant Local search. No optional fastembed, spaCy or procedural agent memory.
"""

import json
import os
import shutil
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from ... import siliconflow
from .. import retrieval
from ..base import MemoryEvent, MemoryItem, MemoryQuery, MemoryUsage

RERANK_URL = "http://127.0.0.1:18082/v1/rerank"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"
MODEL = "Qwen/Qwen3-14B"
TOP_K = 30


SESSION_FORMAT = "named-turns-session-date-v1"


def session_inputs(conversation):
    roles = {conversation["speaker_a"]: "user", conversation["speaker_b"]: "assistant"}
    sessions = {}
    for session in conversation["sessions"]:
        stamp = session["date_time"]
        date = datetime.strptime(stamp.split(" on ")[1], "%d %B, %Y").date().isoformat()
        turns = [
            {"role": roles[m["speaker"]], "content": f"{m['speaker']}: {m['text']}"}
            for m in session["messages"]
        ]
        text = "\n".join([stamp, *(m["content"] for m in turns)])
        turns[0]["content"] = f"[locomo session]\n{stamp}\n" + turns[0]["content"]
        sessions[text] = date, turns
    return sessions


def set_observation_date(messages, date):
    # Mem0 OSS 2.2.1 rejects timestamp on add. Only adjust the SDK's date field.
    before, sep, tail = messages[-1]["content"].rpartition("## Observation Date\n")
    if not sep or "\n\n## Current Date\n" not in tail:
        raise ValueError("Unexpected Mem0 observation date template")
    _, current = tail.split("\n\n## Current Date\n", 1)
    messages[-1]["content"] = before + sep + date + "\n\n## Current Date\n" + current


class Mem0:
    def __init__(self, run: Path, completed: int, slots=None, *, sessions=None):
        os.environ["MEM0_TELEMETRY"] = "False"
        import httpx
        from openai import OpenAI

        self.root = run / "memory"
        self.root.mkdir(exist_ok=True)
        self.sessions = sessions
        self.session_date = None
        self.slots = slots
        self.client = OpenAI(
            base_url=siliconflow.BASE_URL,
            api_key=siliconflow.api_key("Mem0"),
            max_retries=0,
            timeout=90,
        )
        self.bge = retrieval.RetrievalMemory(None)
        self.tokenizer = None
        if path := os.getenv("AMB_BGE_TOKENIZER"):
            from tokenizers import Tokenizer

            self.tokenizer = Tokenizer.from_file(path)
            self.tokenizer.no_truncation()
            self.tokenizer.no_padding()
        self.reranker = httpx.Client(timeout=90, trust_env=False)
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "store"
        self._restore(completed)

    def _restore(self, completed):
        from mem0 import Memory

        if self.path.exists():
            self.db.vector_store.client.close()
            self.db.close()
            shutil.rmtree(self.path)
        self.path.mkdir()
        if completed:
            with ZipFile(self.root / f"slot-{completed % 2}.zip") as archive:
                if int(archive.read("completed")) != completed:
                    raise ValueError("Mem0 snapshot does not match the last completed event")
                archive.extractall(self.path)
        self.db = Memory.from_config(
            {
                "history_db_path": str(self.path / "history.db"),
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "path": str(self.path / "qdrant"),
                        "collection_name": "amb",
                        "embedding_model_dims": 1024,
                        "on_disk": True,
                    },
                },
                "llm": {"provider": "openai", "config": {"model": MODEL, "api_key": "unused"}},
                "embedder": {
                    "provider": "openai",
                    "config": {
                        "model": retrieval.MODEL,
                        "embedding_dims": 1024,
                        "api_key": "unused",
                    },
                },
            }
        )
        self.db.llm.client.close()
        self.db.embedding_model.client.close()
        self.db.llm.generate_response = self._extract
        self.db.embedding_model = self

    def close(self):
        self.db.vector_store.client.close()
        self.db.close()
        self.tmp.cleanup()
        self.client.close()
        self.bge.api.close()
        self.reranker.close()

    def _extract(self, messages, response_format):
        if self.session_date:
            set_observation_date(messages, self.session_date)
        with self.slots if self.slots is not None else nullcontext():
            result = self.client.chat.completions.create(
                messages=messages,
                model=MODEL,
                temperature=0,
                response_format=response_format,
                extra_body={"enable_thinking": False},
            )
        u = result.usage
        self.usage.add_llm(u.prompt_tokens if u else None, u.completion_tokens if u else None)
        text = result.choices[0].message.content
        # The SDK otherwise treats parse failures as a successful empty update.
        facts = json.loads(text or "null")
        if (
            not isinstance(facts, dict)
            or not isinstance(facts.get("memory"), list)
            or any(
                not isinstance(f, dict)
                or not isinstance(f.get("text"), str)
                or not f["text"].strip()
                for f in facts["memory"]
            )
        ):
            raise RuntimeError("Invalid Mem0 extraction response")
        return text

    def embed(self, text, memory_action=None):
        # Mem0 embeds the entire incoming trajectory to find related facts.
        # Bound only this lookup, leaving the extraction prompt untouched.
        if self.tokenizer:
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            if len(tokens.ids) > 8190:
                text = text[: tokens.offsets[8189][1]]
                print("Mem0: truncated BGE lookup to 8190 content tokens", flush=True)
        return self.embed_batch([text], memory_action)[0]

    def embed_batch(self, texts, memory_action=None):
        # Mem0 catches batch errors and falls back to individual requests.
        # Keep the first error so the runner retries the whole write consistently.
        if self.embedding_error:
            raise self.embedding_error
        try:
            return self.bge.embed(texts, self.usage)
        except Exception as exc:
            self.embedding_error = exc
            raise

    def update(self, event: MemoryEvent, *, usage: MemoryUsage):
        if event.kind == "session" and self.sessions is not None:
            date, turns = self.sessions[event.messages[0]["content"]]
            self._add(
                turns, dict(position=event.position, task=event.task, session_date=date), usage
            )
            return
        label = f"{event.task} {event.kind}"
        if event.feedback is not None:
            label += f" feedback={event.feedback:g}"
        content = f"[{label}]\n{retrieval.history_text(event)}"
        self._add(
            [{"role": "user", "content": content}],
            {"position": event.position, "task": event.task},
            usage,
        )

    def _add(self, messages, metadata, usage):
        self.usage = usage
        self.embedding_error = None
        self.session_date = metadata.get("session_date")
        position = metadata["position"]
        try:
            result = self.db.add(messages, user_id="observer", metadata=metadata)
            if self.embedding_error:
                raise self.embedding_error
            usage.actual_writes = len(result["results"])
            # Commit the inactive slot before runner writes .done.json. Keep the
            # previous slot intact in case this copy or the checkpoint is interrupted.
            before = time.monotonic()
            completed = position + 1
            archive = self.path.parent / "snapshot.zip"
            with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=1) as out:
                out.writestr("completed", str(completed))
                for file in self.path.rglob("*"):
                    if file.is_file() and file.name not in {".lock", "completed"}:
                        out.write(file, file.relative_to(self.path))
            shutil.copyfile(archive, self.root / f"slot-{completed % 2}.zip")
            usage.snapshot_elapsed_s = round(time.monotonic() - before, 6)
        except Exception as exc:
            self._restore(position)
            siliconflow.check_account_error(exc.__cause__ or exc, "Mem0")
            raise

    def search(self, query: MemoryQuery, *, usage: MemoryUsage) -> list[MemoryItem]:
        self.usage = usage
        self.embedding_error = None
        hits = self.db.search(
            query.text, filters={"user_id": "observer"}, top_k=TOP_K, threshold=0.0, rerank=False
        )["results"]
        if self.embedding_error:
            raise self.embedding_error
        if not hits:
            return []
        # SDK rerank failures silently restore the original order. Fail visibly here.
        response = self.reranker.post(
            RERANK_URL,
            json={
                "model": RERANK_MODEL,
                "query": query.text,
                "documents": [h["memory"] for h in hits],
            },
        )
        response.raise_for_status()
        body = response.json()
        rows = body["results"]
        if sorted(r["index"] for r in rows) != list(range(len(hits))):
            raise RuntimeError("Reranker did not return every candidate exactly once")
        usage.rerank_calls += 1
        usage.rerank_tokens += body["usage"]["total_tokens"]
        items = []
        for row in rows:
            hit = hits[row["index"]]
            content = hit["memory"]
            if date := hit["metadata"].get("session_date"):
                content = f"[Conversation date: {date}]\n{content}"
            items.append(
                MemoryItem(content, (hit["metadata"]["position"],), row["relevance_score"])
            )
        return items
