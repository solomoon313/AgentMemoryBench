"""Build learning views without modifying either the CLI session or AMB trace."""

import json

from .claude_adapter import _adapt_claude_code_jsonl


def convert(raw: str, *, view: str, reward: float | None = None):
    """A: no Skill, B: official roles, C: attach body, D: receipt only."""
    if view not in ("A", "B", "C", "D"):
        raise ValueError(view)
    events = [json.loads(line) for line in raw.split("\n") if line.strip()]
    skills = set()
    receipts = {}
    kept = []
    for event in events:
        content = event.get("message", {}).get("content")
        if not isinstance(content, list):
            kept.append(event)
            continue
        source = event.get("sourceToolUseID")
        if event.get("isMeta") and source in skills and view != "B":
            if view == "C":
                result = receipts[source]
                if isinstance(result["content"], str):
                    result["content"] = [dict(type="text", text=result["content"])]
                result["content"].extend(content)
            continue
        blocks = []
        for block in content:
            if block.get("type") == "tool_use" and block.get("name") == "Skill":
                skills.add(block["id"])
                if view == "A":
                    continue
            if block.get("type") == "tool_result" and block["tool_use_id"] in skills:
                receipts[block["tool_use_id"]] = block
                if view == "A":
                    continue
            blocks.append(block)
        if blocks:
            event["message"]["content"] = blocks
            kept.append(event)
    md, meta = _adapt_claude_code_jsonl("\n".join(map(json.dumps, kept)), {})
    if reward is not None:
        md += f"\n## Environment Feedback\n\nReward: {reward:g}\n"
        meta["reward"] = reward
    return md, meta
