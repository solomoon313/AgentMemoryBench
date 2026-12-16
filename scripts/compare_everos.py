"""EverOS Personal probe: paired speaker formats, indexing latency and event writes."""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path
from uuid import uuid4

from agentmemorybench.environments.locomo import PUBLIC
from scripts.check_everos import post

QUESTIONS = [
    "Which recreational activity was James pursuing on March 16, 2022?",
    "What type of mobile application does James plan to build with John?",
    "Which of James and John has played The Witcher 3 and who has not?",
    "What did John sign up for?",
]


def session_messages(source, variant):
    session = source["sessions"][0]
    date = datetime.strptime(session["date_time"], "%I:%M %p on %d %B, %Y").replace(
        tzinfo=timezone.utc
    )
    start = int(date.timestamp() * 1000)
    result = []
    for i, turn in enumerate(session["messages"]):
        assistant = variant == "C" and turn["speaker"] == source["speaker_b"]
        result.append(
            dict(
                sender_id="assistant" if assistant else "observer",
                role="assistant" if assistant else "user",
                timestamp=start + i,
                content=f"{turn['speaker']}: {turn['text']}",
            )
        )
    return result


def measure(key, directory, messages, queries, marker=None):
    directory.mkdir(parents=True, exist_ok=True)
    scope = dict(
        app_id="amb-personal-probe", project_id=directory.parent.name + "-" + directory.name
    )
    session = dict(**scope, session_id="event-" + scope["project_id"])
    report = directory / "result.json"
    if report.exists():
        return
    log = directory / "requests.jsonl"
    if log.exists():
        raise RuntimeError(f"Check the unfinished cloud write before resuming {directory}")

    def call(endpoint, payload):
        start = time.monotonic()
        with log.open("a", encoding="utf8") as out:
            print(json.dumps(dict(start=endpoint, scope=scope)), file=out, flush=True)
            data = post(key, endpoint, payload)
            elapsed = round(time.monotonic() - start, 3)
            print(
                json.dumps(dict(endpoint=endpoint, seconds=elapsed, data=data), ensure_ascii=False),
                file=out,
            )
        return data, elapsed

    added, a = call("add", dict(**session, messages=messages, async_mode=False))
    if added["status"] not in ("extracted", "accumulated") or added["message_count"] != len(
        messages
    ):
        raise RuntimeError(f"Unexpected add result: {added}")
    flushed, b = call("flush", session)
    t = time.monotonic()
    print(directory.name, added["status"], flushed["status"], a, b, flush=True)
    if flushed["status"] not in ("extracted", "no_extraction"):
        raise RuntimeError("Unexpected flush status")
    checks = []
    for delay in [0, 2, 5, 10, 20] if marker else [5]:
        time.sleep(delay)
        for query in queries:
            sent = round(time.monotonic() - t, 3)
            data, latency = call(
                "search",
                dict(
                    **scope,
                    user_id="observer",
                    method="hybrid",
                    top_k=10,
                    query=query,
                    include_profile=True,
                ),
            )
            episodes = data.get("episodes") or []
            profiles = data.get("profiles") or []
            if any(
                r.get("project_id", scope["project_id"]) != scope["project_id"]
                for r in episodes + profiles
            ):
                raise RuntimeError("Unexpected project in search")
            texts = [r["episode"] for r in episodes]
            profile = [r["profile_data"] for r in profiles]
            hit = marker.casefold() in json.dumps([texts, profile]).casefold() if marker else None
            checks.append(
                dict(
                    query=query,
                    sent=sent,
                    returned=round(time.monotonic() - t, 3),
                    latency=latency,
                    hit=hit,
                    episodes=len(texts),
                    profiles=len(profile),
                )
            )
        if not marker or hit:
            break
    report.write_text(
        json.dumps(
            dict(
                scope=scope,
                add_s=a,
                flush_s=b,
                messages=len(messages),
                marker=marker,
                searches=checks,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    print(directory.name, checks[-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/everos") / uuid4().hex[:12])
    parser.add_argument("--execution", type=Path, help="Sanitized visible execution text")
    args = parser.parse_args()
    key = (os.getenv("EVEROS_API_KEY") or getpass("EverOS Cloud API key (hidden): ")).strip()
    if not key:
        raise SystemExit("Missing key")
    print(args.output, flush=True)
    with (PUBLIC / "conversations.jsonl").open(encoding="utf8") as f:
        source = next(row for row in map(json.loads, f) if row["conversation_idx"] == 6)
    for n, order in enumerate(["CD", "DC", "CD"], 1):
        for variant in order:
            turns = session_messages(source, variant)
            measure(key, args.output / f"{variant}{n}", turns, QUESTIONS)
    if args.execution:
        for i, (label, content, query) in enumerate(
            [
                (
                    "qa",
                    "[locomo qa feedback=1]\nuser: "
                    + QUESTIONS[0]
                    + "\nassistant: James was bowling on March 16, 2022, and achieved 2 strikes.",
                    QUESTIONS[0],
                ),
                (
                    "db",
                    args.execution.read_text(encoding="utf8"),
                    "How did I query the notes for a decision?",
                ),
            ],
            1,
        ):
            msg = dict(
                role="user",
                sender_id="observer",
                content=content,
                timestamp=turns[0]["timestamp"] + 1000 * i,
            )
            measure(key, args.output / label, [msg], [query])
    for i in range(20):
        marker = "Maple" + uuid4().hex[:6]
        msg = dict(
            role="user",
            sender_id="observer",
            timestamp=int(time.time() * 1000),
            content=f"My dog is named {marker}. We take a long walk each morning.",
        )
        measure(key, args.output / f"time-{i:02d}", [msg], ["What is my dog's name?"], marker)


if __name__ == "__main__":
    main()
