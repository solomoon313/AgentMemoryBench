"""Show the first user input, or a full captured Messages request by turn number."""

import argparse
import json
from pathlib import Path


def reconstruct(path, tokenizer):
    trace = json.loads(path.read_bytes())
    if trace.get("capture") == "messages-v1":
        return json.dumps(trace["initial"]["messages"], ensure_ascii=False, indent=2)
    if "request_start" in trace.get("initial", {}):
        return trace["initial"]["messages"][1]["content"]
    if "user_prompt" in trace.get("context", {}):
        return trace["context"]["user_prompt"]
    checkpoints = path.parent.parent / "checkpoints"
    record = trace.get("memory_search", {}).get("record")
    if record is None:
        for p in sorted(checkpoints.glob("*.done.json")):
            candidate = json.loads(p.read_bytes())["record"]
            if candidate.get("trace") == f"traces/{path.name}":
                record = candidate
                break
    if record is None or "injected_items" not in record:
        raise ValueError("No injection record for this trace")
    from agentmemorybench.agents.claude_code import build_prompts

    parts = []
    for item in record.get("retrieval", []):
        if not item["injected"]:
            continue
        (pos,) = item["positions"]
        data = json.loads((checkpoints / f"{pos:06d}.done.json").read_bytes())
        entry = next(e for e in data["entries"] if e["chunk"] == item["chunk"])
        parts.append(entry["content"])
    if len(parts) != record["injected_items"]:
        raise ValueError("Incomplete injection record")
    memory = "\n\n".join(parts)
    if parts and record["retrieval"][0]["truncated"]:
        from hashlib import sha256

        from tokenizers import Tokenizer

        from agentmemorybench.memories.base import MemoryItem
        from agentmemorybench.memories.budget import pack_memory

        spec = json.loads((checkpoints.parent / "manifest.json").read_bytes())
        config = spec["retrieval"]
        path = tokenizer or Path(spec["tokenizer"])
        if sha256(path.read_bytes()).hexdigest() != config["tokenizer_sha256"]:
            raise ValueError("Tokenizer differs from the original run")
        encoder = Tokenizer.from_file(str(path))
        encoder.no_padding()
        encoder.no_truncation()
        memory = pack_memory([MemoryItem(memory)], encoder, config["memory_tokens"], {})
    return build_prompts(trace["initial"]["messages"], "", memory)[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--turn", type=int, help="Full model request, starting at 1")
    args = parser.parse_args()
    if args.turn is None:
        print(reconstruct(args.trace, args.tokenizer))
    else:
        from agentmemorybench.tracing.messages import model_requests

        requests = model_requests(json.loads(args.trace.read_bytes()))
        for i, request in enumerate(requests, 1):
            if i == args.turn:
                print(json.dumps(request, ensure_ascii=False, indent=2))
                break
        else:
            parser.error("No such model turn")
