"""Run dated LoCoMo-6 D/E/F writes with BGE-M3 and an isolated store per repeat."""

import argparse
import json
import os
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

from agentmemorybench import siliconflow
from agentmemorybench.memories.base import MemoryUsage
from agentmemorybench.memories.mem0.memory import MODEL
from scripts.compare_mem0_inputs import MeasuredWrite, variants


def run(folder, batches, date):
    folder.mkdir(parents=True, exist_ok=True)
    steps = sorted(folder.glob("step-*.json"))
    if (folder / "result.json").exists():
        return json.loads((folder / "result.json").read_text(encoding="utf8"))
    with closing(MeasuredWrite(folder, len(steps))) as bank:
        from mem0.exceptions import LLMError
        from openai import APIConnectionError

        bank.session_date = date
        for i in range(len(steps), len(batches)):
            meta = dict(position=i, task="locomo", session_date=date)
            for attempt in range(6):
                usage = MemoryUsage()
                start = time.monotonic()
                try:
                    bank._add(batches[i], meta, usage)
                    break
                except LLMError as exc:
                    limited = getattr(exc.__cause__, "status_code", None) == 429
                    if attempt == 5 or not (
                        limited or isinstance(exc.__cause__, APIConnectionError)
                    ):
                        raise
                    delay = 65 if limited else 2**attempt
                    print(
                        folder.name,
                        i + 1,
                        type(exc.__cause__).__name__,
                        f"waiting {delay}s",
                        flush=True,
                    )
                    time.sleep(delay)
            row = dict(
                usage=vars(usage),
                raw=bank.raw_facts,
                seconds=bank.seconds,
                write_s=round(time.monotonic() - start, 3),
                observation_date=bank.observed,
                current_date=bank.current,
                prompt_hash=bank.prompt_hash,
            )
            step = folder / f"step-{i:02d}.json"
            step.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf8")
            steps.append(step)
            print(
                folder.name,
                f"{i + 1}/{len(batches)}",
                usage.actual_writes,
                usage.llm_input_tokens,
                usage.llm_output_tokens,
                flush=True,
            )
        records = bank.db.vector_store.list(filters={"user_id": "observer"}, top_k=1000)[0]
        facts = [
            dict(
                position=r.payload["position"],
                date=r.payload["session_date"],
                text=r.payload["data"],
            )
            for r in records
        ]
    rows = [json.loads(p.read_text(encoding="utf8")) for p in steps]
    if len(facts) != sum(r["usage"]["actual_writes"] for r in rows) or any(
        f["date"] != date for f in facts
    ):
        raise RuntimeError("Stored facts disagree with the write log or session date")
    result = dict(
        model=MODEL,
        session_date=date,
        calls=len(rows),
        tokens=sum(r["usage"]["llm_input_tokens"] + r["usage"]["llm_output_tokens"] for r in rows),
        seconds=round(sum(r["seconds"] for r in rows), 3),
        write_s=round(sum(r["write_s"] for r in rows), 3),
        facts=sorted(facts, key=lambda f: f["position"]),
    )
    (folder / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return result


def main():
    os.environ["MEM0_TELEMETRY"] = "False"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/mem0-def"))
    args = parser.parse_args()
    inputs = variants()
    flat, turns = inputs["A"][0], inputs["B"][0]
    stamp = flat[0]["content"].splitlines()[1].split(" on ")[1]
    date = datetime.strptime(stamp, "%d %B, %Y").date().isoformat()
    groups = {"D": [flat], "E": [turns], "F": [[m] for m in turns]}
    results = {k: [] for k in groups}
    for n, order in enumerate(["DEF", "EFD", "FDE", "DFE", "FED"], 1):
        for k in order:
            folder = args.output / f"{k}{n}"
            if not (folder / "result.json").exists() and not os.getenv(siliconflow.MEM0_KEY):
                os.environ[siliconflow.MEM0_KEY] = siliconflow.api_key("Mem0")
            results[k].append(run(folder, groups[k], date))
    for k, rows in results.items():
        sizes = [len(r["facts"]) for r in rows]
        print(k, sizes, mean(sizes), stdev(sizes), sum(r["tokens"] for r in rows))


if __name__ == "__main__":
    main()
