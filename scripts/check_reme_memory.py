"""Run two synthetic events with live Qwen3-14B and BGE-M3, then reopen the workspace."""

import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agentmemorybench import siliconflow
from agentmemorybench.memories.base import MemoryEvent, MemoryQuery, MemoryUsage
from agentmemorybench.memories.reme.memory import ReMe


def main():
    os.environ[siliconflow.REME_KEY] = siliconflow.api_key("ReMe")
    stamp = "3:47 pm on 17 March, 2022"
    text = "I prefer the Orchard database for weekly inventory reports."
    conversation = dict(
        sessions=[
            dict(session_index=1, date_time=stamp, messages=[dict(speaker="James", text=text)])
        ]
    )
    events = [
        dict(kind="session", session=1, text=f"{stamp}\nJames: {text}"),
        dict(kind="execution"),
    ]
    query = "Which database does James prefer for weekly inventory reports?"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with closing(ReMe(root, 0, None, conversation, events)) as bank:
            usage = MemoryUsage()
            bank.update(
                MemoryEvent(
                    0, "locomo", "session", [dict(role="user", content=events[0]["text"])], None
                ),
                usage=usage,
            )
            print("Auto Memory", usage)
            hits = bank.search(MemoryQuery(1, "dbbench-std", query), usage=MemoryUsage())
            if not any("orchard" in h.content.lower() for h in hits):
                raise SystemExit("Preference missing from initial search")
            usage = MemoryUsage()
            fn = dict(name="execute_sql", arguments='{"query":"SHOW TABLES"}')
            bank.update(
                MemoryEvent(
                    1,
                    "dbbench-std",
                    "execution",
                    [
                        dict(role="user", content="Identify the inventory table."),
                        dict(role="assistant", tool_calls=[dict(function=fn)]),
                        dict(role="tool", content="The weekly inventory table is stock_weekly."),
                    ],
                    1,
                ),
                usage=usage,
            )
            print("Auto Memory + Auto Dream", usage)
        with closing(ReMe(root, 2, None, conversation, events)) as bank:
            hits = bank.search(MemoryQuery(2, "locomo", query), usage=MemoryUsage())
            for h in hits:
                print(h.content)
            if not any("orchard" in h.content.lower() for h in hits):
                raise SystemExit("Preference missing after restore")
            print("PASS ReMe session, execution, dream, search and restore")


if __name__ == "__main__":
    main()
