"""Build learning views without modifying either the CLI session or AMB trace."""

import json

from .claude_adapter import _adapt_claude_code_jsonl


def convert(raw: str, *, view: str = "online", reward: float | None = None):
    """Online uses C with a single first query. A/B/C/D preserve the pilot."""
    if view not in ("online", "A", "B", "C", "D"):
        raise ValueError(view)
    events = (json.loads(line) for line in raw.split("\n") if line.strip())
    skills = {}
    receipts = {}
    kept = []
    for event in events:
        content = event.get("message", {}).get("content")
        source = event.get("sourceToolUseID")
        if event.get("isMeta") and source in skills and view != "B":
            if view in ("C", "online"):
                result = receipts[source]
                if isinstance(content, str):
                    content = [dict(type="text", text=content)]
                if isinstance(result["content"], str):
                    result["content"] = [dict(type="text", text=result["content"])]
                result["content"].extend(content)
                skills[source]["body_seen"] = True
            continue
        if not isinstance(content, list):
            kept.append(event)
            continue
        blocks = []
        for block in content:
            if block.get("type") == "tool_use" and block.get("name") == "Skill":
                skills[block["id"]] = dict(name=block["input"].get("skill"), body_seen=False)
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
    md, meta = _adapt_claude_code_jsonl(
        "\n".join(map(json.dumps, kept)), {}, online=view == "online"
    )
    if view == "online":
        meta["skill_calls"] = [
            dict(
                tool_use_id=cid,
                **call,
                success=cid in receipts and not receipts[cid].get("is_error", False),
            )
            for cid, call in skills.items()
        ]
        meta["used_skills"] = list(
            dict.fromkeys(
                c["name"]
                for c in meta["skill_calls"]
                if c["name"] and c["success"] and c["body_seen"]
            )
        )
    if reward is not None:
        md += f"\n## Environment Feedback\n\nReward: {reward:g}\n"
        meta["reward"] = reward
    return md, meta
