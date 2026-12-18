"""Replay one saved QA write on a disposable copy. Uses live memory services."""

import argparse
import json
import shutil
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from agentmemorybench.environments.locomo import PUBLIC
from agentmemorybench.memories.base import MemoryEvent, MemoryUsage
from agentmemorybench.memories.everos.memory import EverOS, PROFILE_MODEL


def probe(run, number, data):
    i = number - 1
    plan = json.loads((run / "manifest.json").read_bytes())
    if i < 1 or plan["memory"] != "everos" or plan["events"][i]["kind"] != "qa":
        raise ValueError("Select an EverOS QA after the first event (one-based)")
    saved = json.loads((run / "checkpoints" / f"{i:06d}.ready.json").read_bytes())
    record = saved["record"]
    if record["position"] != i or record["qa_id"] != plan["events"][i]["qa_id"]:
        raise ValueError("QA checkpoint does not match the plan")
    with (data / "conversations.jsonl").open(encoding="utf8") as f:
        conversation = next(
            row for row in map(json.loads, f) if row["conversation_idx"] == plan["history"]
        )
    event = MemoryEvent(i, "locomo", "qa", saved["messages"], record["reward"])
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "memory").mkdir()
        slot = Path("memory") / f"slot-{i % 2}.zip"
        shutil.copyfile(run / slot, root / slot)
        with closing(EverOS(root, i, None, conversation, plan["events"][:number])) as bank:
            usage = MemoryUsage()
            api = bank.profile_client.chat.completions
            send = api.create

            async def observed(**kwargs):
                if kwargs["model"] != PROFILE_MODEL:
                    raise ValueError("Unexpected Profile model")
                start = time.monotonic()
                print("Profile request", kwargs["model"], flush=True)
                reply = await send(**kwargs)
                print(
                    "Profile reply",
                    reply.choices[0].finish_reason,
                    round(time.monotonic() - start, 2),
                    "s",
                    flush=True,
                )
                return reply

            with patch.object(api, "create", side_effect=observed) as calls:
                bank.update(event, usage=usage)
            if not calls.await_count:
                raise SystemExit("Write finished without a Profile call. Routing not exercised.")
            with ZipFile(root / "memory" / f"slot-{number % 2}.zip") as z:
                if int(z.read("completed")) != number:
                    raise ValueError("Unexpected snapshot position")
            print(
                f"PASS isolated event {number} | profile calls={calls.await_count} | writes={usage.actual_writes}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--event", type=int, required=True)
    parser.add_argument("--data", type=Path, default=PUBLIC)
    args = parser.parse_args()
    probe(args.run, args.event, args.data)
