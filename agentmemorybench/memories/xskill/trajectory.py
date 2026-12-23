"""Build learning views without modifying either the CLI session or AMB trace."""

import json
from pathlib import Path

from .claude_adapter import _adapt_claude_code_jsonl


def recover_from_proxy(path: Path, request: str) -> str:
    """Recover only observed Messages traffic, never private worker grading data."""
    trace = json.loads(path.read_bytes())
    turns = trace.get("turns")
    if (
        trace.get("capture") != "messages-v1"
        or not turns
        or turns[-1].get("stop_reason") != "end_turn"
    ):
        raise ValueError(f"No complete Messages capture in {path}")
    events = [dict(type="user", message=dict(content=request))]
    for index, turn in enumerate(turns):
        delta = turn.get("response", {})
        if (
            turn.get("capture_error")
            or turn.get("http_status") != 200
            or not turn.get("action", {}).get("content")
            or delta.get("replace_history")
            or (index + 1 < len(turns) and "messages" not in delta)
        ):
            raise ValueError(
                f"Incomplete or rewritten Messages history at turn {index + 1} in {path}"
            )
        action = turn["action"]
        events.append(
            dict(type="assistant", message={**action, "model": trace["initial"].get("model")})
        )
        pending = {b["id"]: b["name"] for b in action["content"] if b["type"] == "tool_use"}
        skills = set()
        source = None
        for message in delta.get("messages", []):
            if message["role"] != "user" or not isinstance(message["content"], list):
                raise ValueError(f"Unexpected Messages delta in {path}")
            for block in message["content"]:
                if block["type"] == "tool_result":
                    source = block["tool_use_id"]
                    if source not in pending:
                        raise ValueError(f"Unexpected tool result in {path}")
                    if pending.pop(source) == "Skill" and not block.get("is_error"):
                        skills.add(source)
                    events.append(dict(type="user", message=dict(content=[block])))
                elif block["type"] == "text" and block["text"].startswith(
                    "Base directory for this skill:"
                ):
                    if source not in skills:
                        raise ValueError(f"Unmatched Skill body in {path}")
                    events.append(
                        dict(
                            type="user",
                            isMeta=True,
                            sourceToolUseID=source,
                            message=dict(content=[block]),
                        )
                    )
                    skills.remove(source)
                    source = None
                elif block["type"] != "text" or not block["text"].startswith("<system-reminder>"):
                    raise ValueError(f"Unexpected Messages content in {path}")
        if pending or skills:
            raise ValueError(f"Missing tool result or Skill body in {path}")
    return "\n".join(map(json.dumps, events))


def convert(
    raw: str,
    *,
    view: str = "online",
    reward: float | None = None,
    published: set[str] | None = None,
    collapse_repeats: bool = False,
):
    """Filter only the learning copy. Without a catalog, preserve the full trace."""
    if view not in ("online", "A", "B", "C", "D"):
        raise ValueError(view)
    events = (json.loads(line) for line in raw.split("\n") if line.strip())
    skills = {}
    receipts = {}
    seen = {}
    collapsed = 0
    kept = []
    for event in events:
        content = event.get("message", {}).get("content")
        source = event.get("sourceToolUseID")
        if event.get("isMeta") and source in skills and view != "B":
            if view in ("C", "online"):
                result = receipts[source]
                skills[source]["body_seen"] = True
                if (
                    view == "online"
                    and published is not None
                    and skills[source]["name"] not in published
                ):
                    skills[source]["body_filtered"] = True
                    continue
                if collapse_repeats and not result.get("is_error") and content:
                    key = (skills[source]["name"], json.dumps(content, sort_keys=True))
                    if key in seen and seen[key] != source:
                        content = f"[Repeated Skill body, identical to call {seen[key]}]"
                        collapsed += 1
                    else:
                        seen[key] = source
                if isinstance(content, str):
                    content = [dict(type="text", text=content)]
                if isinstance(result["content"], str):
                    result["content"] = [dict(type="text", text=result["content"])]
                result["content"].extend(content)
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
    if collapsed:
        meta["collapsed_skill_bodies"] = collapsed
    if reward is not None:
        md += f"\n## Environment Feedback\n\nReward: {reward:g}\n"
        meta["reward"] = reward
    return md, meta
