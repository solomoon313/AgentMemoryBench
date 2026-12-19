"""Check a named session and a failed execution, then reopen both from disk."""

import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agentmemorybench.memories.base import MemoryUsage, MemoryEvent, MemoryQuery
from agentmemorybench.memories.everos.memory import EverOS


def main():
    from agentmemorybench import siliconflow

    os.environ[siliconflow.key_name("EverOS")] = siliconflow.api_key("EverOS")
    session = dict(
        session_index=1,
        date_time="3:47 pm on 17 March, 2022",
        messages=[
            dict(speaker="James", text="My dog is named Maple. I went bowling yesterday."),
            dict(
                speaker="John",
                text="I signed up for a programming class. I have never tried bowling.",
            ),
        ],
    )
    conversation = dict(speaker_a="James", speaker_b="John", sessions=[session])
    text = "\n".join(
        [session["date_time"], *(m["speaker"] + ": " + m["text"] for m in session["messages"])]
    )
    events = [dict(kind="session", session=1, text=text), dict(kind="execution"), dict(kind="qa")]
    observations = [
        MemoryEvent(0, "locomo", "session", [dict(role="user", content=text)]),
        MemoryEvent(
            1,
            "os-std",
            "execution",
            [
                dict(role="user", content="Check my npm installation."),
                dict(role="assistant", content="I checked npm and found /usr/bin/npm."),
            ],
            0,
        ),
    ]
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with closing(EverOS(root, 0, None, conversation, events)) as bank:
            for event in observations:
                usage = MemoryUsage()
                bank.update(event, usage=usage)
                print("WRITE", event.kind, usage, flush=True)
                assert usage.actual_writes and usage.llm_calls
        with closing(EverOS(root, 2, None, conversation, events)) as restored:
            usage = MemoryUsage()
            hits = restored.search(
                MemoryQuery(2, "locomo", "What is James's dog's name?"), usage=usage
            )
            print("READ", usage, flush=True)
            for item in hits:
                print("ITEM", item, flush=True)
            assert usage.rerank_calls == 1 and usage.embedding_calls >= 3
            assert any("Maple" in h.content and h.source_positions == (0,) for h in hits)
            assert any("npm" in h.content and h.source_positions == (1,) for h in hits)
            assert len([h for h in hits if h.source_positions == (0,)]) == 1
            print("PASS EverOS session, execution, snapshot and global rerank")


if __name__ == "__main__":
    main()
