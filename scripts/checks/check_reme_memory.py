"""Run two synthetic events with the configured LLM and BGE-M3, then reopen the workspace."""

import os
import json
from unittest.mock import patch
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agentmemorybench import siliconflow
from agentmemorybench.memories.base import MemoryEvent, MemoryQuery, MemoryUsage
from agentmemorybench.memories.reme.memory import ReMe


def main():
    os.environ[siliconflow.key_name("ReMe")] = siliconflow.api_key("ReMe")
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
            notes = sorted(p.relative_to(bank.root) for p in bank.root.glob("daily/*/*.md"))
            digest = sorted(p.relative_to(bank.root) for p in bank.root.glob("digest/**/*.md"))
            print("Daily cards:", *notes)
            print("Digest nodes:", *digest)
            if not digest:
                print("No digest generated. This run only verifies daily memory retrieval.")
            if any(p.parts[1] != "2022-03-17" for p in notes):
                raise SystemExit("Unexpected daily note date")
        with closing(ReMe(root, 2, None, conversation, events)) as bank:
            if any(not (bank.root / p).is_file() for p in notes + digest):
                raise SystemExit("Missing note after restore")
            hits = bank.search(MemoryQuery(2, "locomo", query), usage=MemoryUsage())
            for h in hits:
                print(h.content)
            if not any("orchard" in h.content.lower() for h in hits):
                raise SystemExit("Preference missing after restore")
            observations = bank.search(
                MemoryQuery(2, "dbbench-std", "Which table contains weekly inventory?"),
                usage=MemoryUsage(),
            )
            if not any("stock_weekly" in hit.content.lower() for hit in observations):
                raise SystemExit("Tool observation missing from restored top-5 results")
            print("PASS ReMe preference and tool observation retrieval after restore")


if __name__ == "__main__":
    from openai import AsyncOpenAI

    process = AsyncOpenAI._process_response

    async def inspect_response(client, **kwargs):
        result = kwargs["response"]
        request = result.request
        if request.url.path.endswith("/chat/completions") and result.is_success:
            body = json.loads(request.content)
            data = json.loads(await result.aread())
            choice = data["choices"][0]
            msg = choice["message"]
            print(
                "ReMe HTTP",
                dict(
                    tools=[t["function"]["name"] for t in body.get("tools", [])],
                    finish=choice.get("finish_reason"),
                    fields=sorted(msg),
                    text_chars=len(msg.get("content") or ""),
                    reasoning_chars=len(msg.get("reasoning") or msg.get("reasoning_content") or ""),
                    template=body.get("chat_template_kwargs"),
                    calls=[t["function"]["name"] for t in msg.get("tool_calls") or []],
                    tokens=data.get("usage", {}).get("completion_tokens"),
                ),
                flush=True,
            )
        return await process(client, **kwargs)

    with patch.object(AsyncOpenAI, "_process_response", inspect_response):
        main()
