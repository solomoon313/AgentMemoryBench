"""Live B7 check: three synthetic events, normally six paid Qwen3-14B requests."""

import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from agentmemorybench import siliconflow
from agentmemorybench.memories.ace.memory import ACE
from agentmemorybench.memories.base import MemoryEvent, MemoryQuery, MemoryUsage
from agentmemorybench.memories.budget import DEFAULT_BUDGET


def main():
    os.environ[siliconflow.key_name("ACE")] = siliconflow.api_key("ACE")
    events = [
        MemoryEvent(
            0,
            "locomo",
            "session",
            [
                dict(
                    role="user",
                    content="17 March 2022\nJames: I keep inventory records in the Orchard database.\nJohn: I will use Orchard for inventory reports.",
                )
            ],
        ),
        MemoryEvent(
            1,
            "locomo",
            "qa",
            [
                dict(role="user", content="Where does James keep inventory records?"),
                dict(role="assistant", content="Orchard"),
            ],
            1,
        ),
        MemoryEvent(
            2,
            "dbbench-std",
            "execution",
            [
                dict(role="user", content="Find the maximum price in inventory."),
                dict(
                    role="assistant",
                    tool_calls=[
                        dict(
                            function=dict(
                                name="execute_sql",
                                arguments='{"query":"SELECT MAX(price) FROM items"}',
                            )
                        )
                    ],
                ),
                dict(role="tool", content="Unknown table items"),
            ],
            0,
        ),
    ]
    with TemporaryDirectory() as tmp:
        ctx = SimpleNamespace(
            run=Path(tmp),
            completed=[],
            plan=dict(events=events),
            slots=None,
            memory_tokens=DEFAULT_BUDGET,
        )
        with closing(ACE(ctx)) as bank:
            for event in events:
                usage = MemoryUsage()
                if event.kind != "session":
                    items = bank.search(
                        MemoryQuery(event.position, event.task, event.messages[0]["content"]),
                        usage=MemoryUsage(),
                    )
                    event = replace(event, injected_chars=len(items[0].content) if items else 0)
                bank.update(event, usage=usage)
                print(event.kind, usage)
                if usage.llm_calls != 2:
                    raise SystemExit("Expected one reflection and one curation per event")
            before = bank.search(MemoryQuery(3, "locomo", "inventory"), usage=MemoryUsage())
        ctx.completed = events
        with closing(ACE(ctx)) as bank:
            after = bank.search(MemoryQuery(3, "locomo", "inventory"), usage=MemoryUsage())
        if not after or after != before:
            raise SystemExit("Missing or inconsistent playbook after restore")
        print(after[0].content)
        print("PASS ACE role calls and restore. Inspect the generated playbook for quality.")


if __name__ == "__main__":
    main()
