"""One paid extraction, local embedding and rerank, then a clean storage reopen."""

import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agentmemorybench.evaluation.locomo import siliconflow_api_key
from agentmemorybench.memories.base import MemoryEvent, MemoryQuery, MemoryUsage
from agentmemorybench.memories.mem0.memory import Mem0


def main():
    os.environ["MEM0_SILICONFLOW_API_KEY"] = siliconflow_api_key("Mem0")
    event = MemoryEvent(
        0,
        "locomo",
        "session",
        [
            {
                "role": "user",
                "content": "17 March 2022\nJames: My dog is named Maple. I play tennis.",
            }
        ],
    )
    with TemporaryDirectory() as folder:
        usage = MemoryUsage()
        with closing(Mem0(Path(folder), 0)) as bank:
            bank.update(event, usage=usage)
        with closing(Mem0(Path(folder), 1)) as restored:
            items = restored.search(
                MemoryQuery(1, "locomo", "What is the dog's name?"), usage=usage
            )
        print(usage)
        for item in items:
            print(item)
        if not any(
            "maple" in item.content.lower() and item.source_positions == (0,) for item in items
        ):
            raise SystemExit(
                "Expected the name Maple in the restored facts. Inspect the extraction."
            )
        print("PASS Mem0 + Qwen3-14B + BGE-M3 + reranker + snapshot restore")


if __name__ == "__main__":
    main()
