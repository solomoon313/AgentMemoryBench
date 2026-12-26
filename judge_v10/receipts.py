"""Confirm that each successful evidence call reached the model before attribution."""

from hashlib import sha256

from agentmemorybench.tracing.messages import model_requests


def add_result_hashes(row, session):
    """Run in memory before throwing away the Judge session. Does not store raw results."""
    for call, turn in zip(row["calls"], session.turns, strict=True):
        text = turn["response"]["messages"][0]["content"]
        call["result_sha256"] = sha256(text.encode()).hexdigest()


def audit_receipts(
    row,
    trace,
    *,
    lock="lock_decision",
    commit="commit_attribution",
    memory="get_injected_memory",
):
    """Use with an accepted verdict. Turns are one-based. Never changes the verdict.

    Require exact text in the request that produced the commit, including after
    history replacement. Unmatched and ambiguous calls are review cases.
    """
    verified = []
    commit_turn = None

    def result(reason):
        return dict(
            ok=reason == "verified",
            reason=reason,
            commit_turn=commit_turn,
            verified=verified,
        )

    if not row.get("verdict"):
        return result("no_verdict")
    if trace.get("capture") != "messages-v1":
        return result("missing_capture")
    calls = row["calls"]
    commits = [
        i for i, c in enumerate(calls) if c["tool"] == commit and not c.get("error")
    ]
    if len(commits) != 1:
        return result("ambiguous_commit")
    stop = commits[0]
    uses = []
    requests = []
    for n, (request, turn) in enumerate(zip(model_requests(trace), trace["turns"]), 1):
        requests.append(request)
        content = (turn.get("action") or {}).get("content")
        if isinstance(content, list):
            uses.extend((n, b) for b in content if b["type"] == "tool_use")

    # Parallel reads may reach the MCP server in a different within-turn order.
    # Match by name and arguments, consuming each model tool ID at most once.
    mapped = []
    seen = set()
    previous = 0
    for c in calls[: stop + 1]:
        match = next(
            (
                (n, b)
                for n, b in uses
                if b["id"] not in seen
                and b["name"].removeprefix("mcp__amb__") == c["tool"]
                and b["input"] == c["args"]
            ),
            None,
        )
        if not match:
            return result("unmatched_call")
        n, block = match
        key = block["id"]
        if n < previous or sum(b["id"] == key for _, b in uses) != 1:
            return result("ambiguous_order_or_id")
        seen.add(key)
        previous = n
        if not c.get("error"):
            mapped.append((n, key, c))
    commit_turn = mapped[-1][0]
    if any(
        t.get("capture_error") or not t.get("action")
        for t in trace["turns"][:commit_turn]
    ):
        return result("capture_gap")
    locks = [(n, key, c) for n, key, c in mapped if c["tool"] == lock]
    if len(locks) != 1:
        return result("missing_or_duplicate_lock")
    lock_turn, lock_id, lock_call = locks[0]
    memory_turns = {n for n, _, c in mapped if c["tool"] == memory}
    if not memory_turns:
        return result("missing_memory_read")
    if min(memory_turns) <= lock_turn:
        return result("memory_before_lock_receipt")

    def matches(turn, key, call):
        receipts = [
            b
            for msg in requests[turn - 1]["messages"]
            if msg["role"] == "user" and isinstance(msg["content"], list)
            for b in msg["content"]
            if b["type"] == "tool_result" and b["tool_use_id"] == key
        ]
        if len(receipts) != 1 or receipts[0].get("is_error"):
            return False
        text = receipts[0]["content"]
        if isinstance(text, list):
            if len(text) != 1 or text[0]["type"] != "text":
                return False
            text = text[0]["text"]
        return sha256(text.encode()).hexdigest() == call["result_sha256"]

    for n, key, call in mapped[:-1]:
        if n == commit_turn:
            return result("same_turn_as_commit")
        if not call.get("result_sha256"):
            return result("missing_result_hash")
        if not matches(commit_turn, key, call):
            return result("receipt_missing_or_changed")
        verified.append(
            dict(
                turn=n,
                tool=call["tool"],
                tool_use_id=key,
                result_sha256=call["result_sha256"],
            )
        )
    if not all(matches(n, lock_id, lock_call) for n in memory_turns):
        return result("lock_receipt_missing_at_read")
    return result("verified")
