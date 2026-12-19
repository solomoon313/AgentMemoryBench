"""One extraction, local embedding and rerank, then a clean storage reopen."""

import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agentmemorybench import siliconflow
from agentmemorybench.memories.base import MemoryEvent, MemoryQuery, MemoryUsage
from agentmemorybench.memories.mem0.memory import Mem0, session_inputs


def main():
    os.environ[siliconflow.key_name("Mem0")] = siliconflow.api_key("Mem0")
    sessions = session_inputs(
        dict(
            speaker_a="James",
            speaker_b="John",
            sessions=[
                dict(
                    date_time="3:47 pm on 17 March, 2022",
                    messages=[
                        dict(speaker="John", text="What is your dog's name?"),
                        dict(speaker="James", text="My dog is named Maple. I play tennis."),
                    ],
                )
            ],
        )
    )
    event = MemoryEvent(0, "locomo", "session", [dict(role="user", content=next(iter(sessions)))])
    with TemporaryDirectory() as folder:
        usage = MemoryUsage()
        with closing(Mem0(Path(folder), 0, sessions=sessions)) as bank:
            bank.update(event, usage=usage)
        with closing(Mem0(Path(folder), 1)) as restored:
            items = restored.search(
                MemoryQuery(1, "locomo", "What is the dog's name?"), usage=usage
            )
        print(usage)
        for item in items:
            print(item)
        if not any(
            "maple" in item.content.lower()
            and item.content.startswith("[Conversation date: 2022-03-17]")
            and item.source_positions == (0,)
            for item in items
        ):
            raise SystemExit(
                "Expected the name Maple in the restored facts. Inspect the extraction."
            )
        print("PASS Mem0 + Qwen3-14B + BGE-M3 + reranker + snapshot restore")


if __name__ == "__main__":
    main()
