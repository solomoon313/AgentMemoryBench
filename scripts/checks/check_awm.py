"""One paid induction and two local embedding stages, without a Docker session."""

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from agentmemorybench.memories.awm.memory import AWM
from agentmemorybench.memories.base import MemoryEvent, MemoryQuery, MemoryUsage


def example(position=0):
    table, key, measure = [
        ("standings", "team", "wins"),
        ("catalog", "book", "sales"),
        ("flights", "route", "distance"),
        ("weather", "station", "rainfall"),
        ("inventory", "product", "stock"),
    ][position]
    messages = [dict(role="user", content=f"Find the {key} with the highest {measure} in {table}.")]
    value = [8, 421, 739, 64, 103][position]
    name = ["Owls", "Hamlet", "SEA-SFO", "North", "Pens"][position]
    for sql, output in [
        (f"SHOW COLUMNS FROM {table}", f"{key}, {measure}"),
        (f"SELECT MAX({measure}) FROM {table}", str(value)),
        (f"SELECT {key} FROM {table} WHERE {measure} = {value}", name),
    ]:
        fn = dict(name="execute_sql", arguments=json.dumps({"query": sql}))
        messages.append(dict(role="assistant", tool_calls=[dict(function=fn)]))
        messages.append(dict(role="tool", content=output))
    return MemoryEvent(position, "dbbench-std", "execution", messages, 1)


def main():
    with TemporaryDirectory() as tmp, closing(AWM(None, "local", Path(tmp))) as bank:
        for i in range(5):
            usage = MemoryUsage()
            bank.update(example(i), usage=usage)
            if i < 4:
                assert not bank.entries and not usage.llm_calls
        print("WRITE", usage)
        if not usage.actual_writes:
            raise SystemExit("No workflow extracted from the five synthetic SQL traces")
        query = MemoryQuery(
            5, "dbbench-std", "Which cities have the largest population in the census table?"
        )
        usage = MemoryUsage()
        hits = bank.search(query, usage=usage)
        print("SEARCH", usage)
        for item in hits:
            print(item.content)
        if not hits or hits[0].source_positions != tuple(range(5)):
            raise SystemExit("Expected a workflow from the five previous events")
        print(
            "PASS AWM induction and cross-task retrieval. Review the printed steps for specificity."
        )


if __name__ == "__main__":
    main()
