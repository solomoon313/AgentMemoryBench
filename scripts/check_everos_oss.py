"""Local EverOS 1.8.0 smoke test. Run in its own environment with an isolated EVEROS_ROOT."""

import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
from pathlib import Path
from uuid import uuid4

import everos
from everos.entrypoints.api.app import create_app
from fastapi.testclient import TestClient
from openai.resources.chat.completions import AsyncCompletions
from openai.resources.embeddings import AsyncEmbeddings

calls = []
attempts = 0


def meter(resource):
    original = resource.create

    async def counted(self, *args, **kwargs):
        global attempts
        if resource is AsyncCompletions:
            attempts += 1
            if attempts > 20:
                raise RuntimeError("Probe LLM budget reached")
        result = await original(self, *args, **kwargs)
        usage = result.usage
        calls.append(dict(model=kwargs["model"], tokens=usage.total_tokens if usage else None))
        return result

    resource.create = counted


def request(client, endpoint, body):
    response = client.post("/api/v2/memory/" + endpoint, json=body)
    response.raise_for_status()
    return response.json()["data"]


def probe(client, project, name, other, write):
    scope = dict(app_id="amb-personal", project_id=project)
    session = dict(**scope, session_id="session-" + project)
    start = time.monotonic()
    if write:
        texts = [
            f"James: My dog's name is {name}. Yesterday I went bowling and got two strikes.",
            "John: I have never tried bowling. I signed up for a programming class.",
        ]
        messages = [
            dict(sender_id="observer", role="user", timestamp=1647532020000 + i, content=text)
            for i, text in enumerate(texts)
        ]
        added = request(client, "add", dict(**session, messages=messages, async_mode=False))
        flushed = request(client, "flush", session)
        print("WRITE", project, added, flushed, round(time.monotonic() - start, 2), flush=True)

    for delay in [0, 2, 5, 10, 20]:
        time.sleep(delay)
        data = request(
            client,
            "search",
            dict(
                **scope,
                user_id="observer",
                query="What is the name of James's dog?",
                method="hybrid",
                top_k=10,
                include_profile=True,
            ),
        )
        facts = [e["episode"] for e in data["episodes"]]
        visible = json.dumps([facts, data.get("profiles")]).casefold()
        assert other.lower() not in visible
        assert not data.get("agent_skills") and not data.get("agent_cases")
        if name.lower() in json.dumps(facts).lower():
            print(
                "HIT",
                project,
                len(data["episodes"]),
                len(data.get("profiles") or []),
                facts,
                flush=True,
            )
            return
    raise RuntimeError(f"Missing fact for {project}")


def main():
    write = len(sys.argv) == 1
    root = Path(os.environ["EVEROS_ROOT"])
    if write:
        root.mkdir(parents=True, exist_ok=True)
        if not (root / "everos.toml").exists():
            shutil.copyfile(Path(__file__).with_name("everos_probe.toml"), root / "everos.toml")
        if not (root / "ome.toml").exists():
            shutil.copyfile(
                Path(everos.__file__).parent / "config/default_ome.toml", root / "ome.toml"
            )
        if not os.getenv("EVEROS_LLM__API_KEY"):
            os.environ["EVEROS_LLM__API_KEY"] = getpass("SiliconFlow key (hidden): ").strip()
    else:
        # A fresh process must be able to retrieve without a remote LLM.
        os.environ["EVEROS_LLM__BASE_URL"] = "http://127.0.0.1:18299/v1"
        os.environ["EVEROS_LLM__API_KEY"] = "offline"
    run = uuid4().hex[:10] if write else sys.argv[1]
    print("RUN", run, flush=True)
    meter(AsyncCompletions)
    meter(AsyncEmbeddings)
    try:
        with TestClient(create_app()) as client:
            health = client.get("/health").json()
            print("HEALTH", health["version"], health["capabilities"], flush=True)
            assert health["capabilities"]["embed"]
            with ThreadPoolExecutor(2) as pool:
                jobs = [
                    pool.submit(probe, client, run + str(i), name, other, write)
                    for i, (name, other) in enumerate([("Maple", "Juniper"), ("Juniper", "Maple")])
                ]
                for job in jobs:
                    job.result()
            print("INDEX", client.get("/health").json()["cascade"], flush=True)
        print("PASS episode isolation", run, "write" if write else "read", flush=True)
    finally:
        print("USAGE", json.dumps(dict(attempts=attempts, calls=calls)), flush=True)


if __name__ == "__main__":
    main()
