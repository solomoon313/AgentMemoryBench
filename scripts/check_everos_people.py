"""Probe per-speaker profiles and episode ownership using one public LoCoMo session."""

import json
import os
import shutil
import time
from datetime import datetime, timezone
from getpass import getpass
from pathlib import Path

import everos
from everos.entrypoints.api.app import create_app
from fastapi.testclient import TestClient
from openai.resources.chat.completions import AsyncCompletions
from openai.resources.embeddings import AsyncEmbeddings

from scripts.check_everos_oss import calls, meter, request


def inspect_results(root):
    # App-side union for this probe only. Owner-specific scores are not calibrated.
    for key in ("qa", "os"):
        episodes = {}
        profiles = {}
        for user in ("james", "john", "observer"):
            hit = json.loads((root / f"{user}-{key}.json").read_text(encoding="utf8"))
            assert not hit.get("agent_cases") and not hit.get("agent_skills")
            for item in hit["episodes"]:
                assert item["user_id"] == user
                identity = item["session_id"], item["episode"]
                episodes.setdefault(identity, set()).add(user)
            for item in hit.get("profiles") or []:
                assert item["user_id"] == user
                profiles[user] = len(item["profile_data"]["explicit_info"])
        assert len(episodes) == 2
        assert {sid: owners for (sid, _), owners in episodes.items()} == {
            "dialogue": {"james", "john"},
            "execution": {"observer"},
        }
        assert profiles.get("james", 0) and profiles.get("john", 0)
        print("PASS", key, "unique episodes", len(episodes), "explicit profile items", profiles)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", type=Path, help="Check saved responses without model calls")
    args = parser.parse_args()
    if args.inspect:
        return inspect_results(args.inspect)
    root = Path(os.environ["EVEROS_ROOT"])
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__).with_name("everos_probe.toml"), root / "everos.toml")
    shutil.copyfile(Path(everos.__file__).parent / "config/default_ome.toml", root / "ome.toml")
    if not os.getenv("EVEROS_LLM__API_KEY"):
        os.environ["EVEROS_LLM__API_KEY"] = getpass("SiliconFlow Memory key: ").strip()
    data = Path(".venv/locomo-refined/data/public/conversations.jsonl")
    with data.open(encoding="utf8") as f:
        row = next(r for r in map(json.loads, f) if r["conversation_idx"] == 6)
    session = row["sessions"][0]
    stamp = datetime.strptime(session["date_time"], "%I:%M %p on %d %B, %Y").replace(
        tzinfo=timezone.utc
    )
    start = int(stamp.timestamp() * 1000)
    messages = [
        dict(
            sender_id=m["speaker"].lower(),
            sender_name=m["speaker"],
            role="user",
            timestamp=start + i,
            content=m["text"],
        )
        for i, m in enumerate(session["messages"])
    ]
    scope = dict(app_id="amb", project_id="people")
    meter(AsyncCompletions)
    meter(AsyncEmbeddings)
    with TestClient(create_app()) as client:
        assert client.get("/health").json()["capabilities"]["embed"]
        for sid, turns in [
            ("dialogue", messages),
            (
                "execution",
                [
                    dict(
                        sender_id="observer",
                        role="user",
                        timestamp=start + 1000,
                        content="[os-std execution feedback=1] I ran which npm and verified npm was installed at /usr/bin/npm.",
                    )
                ],
            ),
        ]:
            batch = dict(**scope, session_id=sid)
            print(
                "ADD",
                request(client, "add", dict(**batch, messages=turns, async_mode=False)),
                flush=True,
            )
            print("FLUSH", request(client, "flush", batch), flush=True)
        for _ in range(24):
            time.sleep(3)
            cascade = client.get("/health").json()["cascade"]
            print("INDEX", cascade["index_rows"], flush=True)
            if cascade["index_rows"]["user_profile"] >= 2 and not cascade["pending"]:
                break
        for user in ("james", "john", "observer"):
            for key, query in [
                ("qa", "Who went bowling on March 16, 2022?"),
                ("os", "How did I check npm was installed?"),
            ]:
                hit = request(
                    client,
                    "search",
                    dict(
                        **scope,
                        user_id=user,
                        query=query,
                        method="hybrid",
                        top_k=10,
                        include_profile=True,
                    ),
                )
                (root / f"{user}-{key}.json").write_text(
                    json.dumps(hit, ensure_ascii=False, indent=2), encoding="utf8"
                )
                print(
                    "HIT",
                    user,
                    key,
                    len(hit["episodes"]),
                    len(hit.get("profiles") or []),
                    flush=True,
                )
    (root / "usage.json").write_text(json.dumps(calls), encoding="utf8")
    inspect_results(root)


if __name__ == "__main__":
    main()
