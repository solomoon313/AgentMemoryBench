"""Probe EverOS Cloud personal memory in two fresh projects. No benchmark data."""

import json
import os
import time
from getpass import getpass
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

BASE = "https://api.evermind.ai/api/v2/memory/"


def post(key, endpoint, payload):
    req = Request(
        BASE + endpoint,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    try:
        with urlopen(req, timeout=120) as response:
            return json.load(response)["data"]
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace").replace(key, "[redacted]")
        raise RuntimeError(f"{endpoint} HTTP {exc.code}: {detail[:300]}") from None


def probe(key):
    run = uuid4().hex[:12]
    user = "observer-" + run
    names = ("Maple", "Juniper")
    print(f"EverOS Cloud | app=amb-probe | run={run}", flush=True)
    scopes = []
    for i, name in enumerate(names):
        project = f"{run}-{i}"
        scope = dict(app_id="amb-probe", project_id=project)
        session = dict(**scope, session_id=f"session-{project}")
        now = int(time.time() * 1000)
        messages = [
            dict(
                sender_id=user,
                role="user",
                timestamp=now - 1000,
                content=f"My dog is named {name}. I walk my dog every morning before work.",
            ),
            dict(
                sender_id="assistant-" + run,
                role="assistant",
                timestamp=now,
                content="I will remember your dog's name and your morning routine.",
            ),
        ]
        start = time.monotonic()
        added = post(key, "add", dict(**session, messages=messages, async_mode=False))
        print(f"{project} add={added['status']} {time.monotonic() - start:.2f}s", flush=True)
        if added["status"] not in ("accumulated", "extracted"):
            raise RuntimeError("Expected synchronous add")
        flushed = post(key, "flush", session)
        t = time.monotonic()
        print(f"{project} flush={flushed['status']} write+flush={t - start:.2f}s", flush=True)
        scopes.append((scope, t))

    pending = {0, 1}
    calls = 0
    for delay in (0, 2, 4, 8, 15, 30):
        time.sleep(delay)
        for i in sorted(pending):
            scope, t = scopes[i]
            result = post(
                key,
                "search",
                dict(
                    **scope,
                    user_id=user,
                    query="What is my dog's name?",
                    method="hybrid",
                    top_k=5,
                    include_profile=True,
                ),
            )
            calls += 1
            episodes, profiles = result.get("episodes") or [], result.get("profiles") or []
            text = json.dumps([episodes, profiles]).casefold()
            own = names[i].casefold() in text
            foreign = names[1 - i].casefold() in text
            print(
                f"{scope['project_id']} after_flush={time.monotonic() - t:.2f}s "
                f"episodes={len(episodes)} profiles={len(profiles)} own={own} foreign={foreign}",
                flush=True,
            )
            if foreign:
                raise RuntimeError("Other project's marker found in personal memory")
            if own:
                pending.remove(i)
        if not pending:
            print(f"PASS personal memory | add=2 flush=2 search={calls}")
            return
    raise RuntimeError("Expected facts not visible within the search window")


def main():
    key = (os.getenv("EVEROS_API_KEY") or getpass("EverOS Cloud API key (hidden): ")).strip()
    if not key:
        raise SystemExit("EverOS API key required")
    probe(key)


if __name__ == "__main__":
    main()
