"""Offline V8 -> V9 adapter. Keep frozen inputs intact on validation failure."""

from hashlib import sha256
import re

from agentmemorybench.tracing.messages import model_requests
from judge_v8.evidence import pair, texts
from scripts.replay_flip_audit import METHODS, PREFIX, read
from .native import units


def recover(method, payload, result, folder, online):
    """Return visible units and evidence source. Only First is bounded by target position."""
    rec = result["record"]
    hits = rec.get("retrieval", [])
    n = rec["injected_items"]
    shown = [i for i, h in enumerate(hits) if h["injected"]]
    recent = method == "recent-context"
    start = len(hits) - n if recent else 0
    if (
        rec["retrieved_items"] != len(hits)
        or shown != list(range(start, start + n))
        or n != len(shown)
        or bool(n) != bool(payload)
        or rec.get("injected_chars", len(payload)) != len(payload)
        or any(h["truncated"] and i != start for i, h in enumerate(hits))
        or rec["truncated"] != (len(hits) > n or any(h["truncated"] for h in hits))
        or rec["read_positions"] != [p for i in shown for p in hits[i]["positions"]]
    ):
        raise ValueError("packing metadata mismatch")
    if online and any(
        not 0 <= p < rec["position"] for h in hits for p in h["positions"]
    ):
        raise ValueError("nonhistorical First source")
    if payload and method == "ace" and (n != 1 or len(hits) != 1):
        raise ValueError("expected one playbook")
    if not online:
        rows = result["candidates"]
        if len(rows) != len(hits) or any(
            (r["source_positions"], r["chunk"], r["score"])
            != (h["positions"], h["chunk"], h["score"])
            for r, h in zip(rows, hits)
        ):
            raise ValueError("candidate provenance mismatch")
        candidates = [r["content"] for r in rows]
        source = "replay_candidates"
    elif method in ("streamicl", "chunk-rag", "recent-context", "awm"):
        candidates = []
        checkpoints = {}
        offset = 0
        for i, h in enumerate(hits):
            positions = h["positions"]
            if method == "awm" and not h["injected"]:
                break  # No need to guess the identity of hidden workflows.
            p = positions[-1]
            if p not in checkpoints:
                checkpoint = read(folder / "checkpoints" / f"{p:06d}.done.json")
                if checkpoint["record"]["position"] != p:
                    raise ValueError("source checkpoint mismatch")
                checkpoints[p] = checkpoint["entries"]
            matches = [
                e["content"]
                for e in checkpoints[p]
                if e["position"] == p
                and e["chunk"] == h["chunk"]
                and e.get("positions", [p]) == positions
            ]
            if method == "awm":
                matches = [
                    t
                    for t in matches
                    if (
                        t.startswith(payload) and len(t) > len(payload)
                        if h["truncated"]
                        else payload.startswith(t + "\n\n", offset)
                        if i + 1 < n
                        else payload[offset:] == t
                    )
                ]
                if len(matches) > 1:
                    return units(method, payload, rec, []), "ambiguous_workflows"
            if len(matches) != 1:
                raise ValueError("source text mismatch")
            candidates.append(matches[0])
            offset += len(matches[0]) + 2
        source = "first_checkpoint"
    elif payload and method == "ace":
        book = read(folder / "playbook" / f"{rec['position'] - 1:06d}.json")["state"]
        if book["positions"] != hits[0]["positions"]:
            raise ValueError("playbook provenance mismatch")
        candidates = [book["text"]]
        source = "first_playbook"
    elif payload:
        # Every separator must be used if there are exactly n-1 possible starts.
        # A single item can contain any number of blank lines.
        if n > 1:
            count = sum(1 for _ in re.finditer(r"(?=\n\n)", payload))
            if count < n - 1:
                raise ValueError("missing separators")
            if count > n - 1:
                return units(method, payload, rec, []), "ambiguous_separators"
        candidates = [payload] if n == 1 else payload.split("\n\n")
        source = "first_count"
    else:
        return [], "empty"

    if not payload:
        return [], "empty"
    # ACE packed one MemoryItem. Never split on unverified bullet-like lines.
    parts = units("book" if method == "ace" else method, payload, rec, candidates)
    if recent and rec.get("recent_offset_chars", 0) + len(payload) != len(
        "\n\n".join(candidates)
    ):
        raise ValueError("incomplete suffix")
    if not recent and parts[-1]["offset"] + len(parts[-1]["text"]) != len(payload):
        raise ValueError("incomplete prefix")
    if source == "first_count":
        parts[0]["partial"] = hits[0]["truncated"]
    if any(
        p["rank"] != i + 1
        or p["partial"] != hits[i]["truncated"]
        or (p["partial"] and not recent and n != 1)
        for p, i in zip(parts, shown)
    ):
        raise ValueError("item exposure mismatch")
    return parts, source


def check_receipts(run, trace, requests):
    """Worker observations need a matching model-facing receipt before the next decision."""
    events = run["events"][:-1]  # The final V8 outcome is an annotation.
    calls = {}
    for i, event in enumerate(events):
        if event["kind"] != "action":
            continue
        step = event["step"]
        if step not in calls:
            content = trace["turns"][step - 1]["action"]["content"]
            calls[step] = iter(b for b in content if b["type"] == "tool_use")
        call = next(calls[step], None)
        if not call:
            raise ValueError("missing tool call")
        if call["name"] == "Skill" or event.get("attempted_only"):
            continue
        observations = []
        for e in events[i + 1 :]:
            if e["kind"] != "observation" or e["step"] != step:
                break
            observations.append(e)
        if not observations or observations[0].get("origin") == "model_error_receipt":
            continue
        if step >= len(requests):
            raise ValueError("no next request for Worker observation")
        receipts = [
            b
            for msg in requests[step]["messages"]
            if msg["role"] == "user" and isinstance(msg["content"], list)
            for b in msg["content"]
            if b["type"] == "tool_result" and b["tool_use_id"] == call["id"]
        ]
        if (
            len(receipts) != 1
            or receipts[0].get("is_error")
            or texts(receipts[0]) != [e["text"] for e in observations]
        ):
            raise ValueError("model receipt differs from Worker observations")
        for obs in observations:
            obs["origin"] = "verified_tool_receipt"


def upgrade(item, case, src, root, first):
    """Call before masking or enriching the frozen V8 item. Same API as native.upgrade."""
    meta = item["meta"]
    method = meta["method"]
    states = {"First": case["online"], **{f"M{v['round']}": v for v in case["replay"]}}
    a, b = meta["before"], meta["after"]
    if (
        method not in METHODS
        or root.name != method
        or list(states).index(b) != list(states).index(a) + 1
        or (states[a]["reward"] == 1) == (states[b]["reward"] == 1)
    ):
        raise ValueError("not an adjacent flip")
    fresh = pair(case, states[a], states[b], src, root, first, recheck=True)
    # Older V8 did not annotate an independently matching legacy text exit.
    if fresh != item and "case" in fresh and "case" in item:
        for s, flags in fresh["meta"]["flags"].items():
            if (
                "legacy_text_match" in flags
                and "legacy_text_match" not in meta["flags"][s]
            ):
                flags.remove("legacy_text_match")
    if "case" not in fresh or fresh != item:
        raise ValueError("V8 evidence changed or requires review")
    boundaries = {}
    for s, label in zip("AB", (a, b)):
        run = fresh["case"][s]
        events = run["events"]
        mem = [e for e in events if e["kind"] == "memory"]
        online = label == "First"
        folder = (src if online else root) / meta["stream"]
        v = states[label]
        result = read(folder / v["checkpoint" if online else "result"])
        rec = result["record"]
        if not online and (
            result["snapshot"] != v["round"]
            or result["segment"] != case["segment"]
            or result["source_position"] != meta["position"]
            or result["online"] != states["First"]["reward"]
            or result.get("evaluation_round", v["round"]) != v["round"]
        ):
            raise ValueError("wrong replay result")
        if not online:
            plan = read(folder / "plan.json")
            cutoff = plan["snapshots"]["points"][f"{v['round']:03d}"]["completed"]
            if (
                plan.get("frozen_null")
                or meta["position"] >= cutoff
                or any(
                    not 0 <= p < cutoff
                    for h in rec.get("retrieval", [])
                    for p in h["positions"]
                )
            ):
                raise ValueError("wrong snapshot cutoff")
        trace = rec.get("trace")
        if v.get("trace") != (trace if online else f"{v['round']:03d}/{trace}"):
            raise ValueError("trace reference drift")
        legacy = "reconstructed" in meta["flags"][s]
        if legacy:
            payload = first[method, meta["stream"], meta["position"]]["memory"]
            visible = [1]
        else:
            t = read(folder / v["trace"])
            requests = list(model_requests(t))
            initial = requests[0]["messages"][0]
            if initial["role"] != "user":
                raise ValueError("wrong prompt role")
            prompt = texts(initial)[-1]
            n = rec.get("injected_chars", 0)
            payload = prompt[len(PREFIX) : len(PREFIX) + n]
            visible = [
                i
                for i, r in enumerate(requests, 1)
                if r["messages"][0]["role"] == "user"
                and prompt in texts(r["messages"][0])
            ]
            if meta["kind"] == "execution":
                check_receipts(run, t, requests)
        if method == "xskill":
            if payload or any(e["origin"] != "skill" for e in mem):
                raise ValueError("unexpected XSkill injection")
            for e in mem:
                step = e["step"]
                following = requests[step - 1]["messages"]
                calls = t["turns"][step - 2]["action"]["content"]
                (key,) = (c["id"] for c in calls if c["type"] == "tool_use")
                linked = False
                found = False
                for msg in following:
                    if msg["role"] != "user" or isinstance(msg["content"], str):
                        continue
                    for block in msg["content"]:
                        if block["type"] == "tool_result":
                            linked = block["tool_use_id"] == key
                        elif block.get("text") == e["text"] and linked:
                            found = True
                if not found:
                    raise ValueError("unlinked Skill body")
                e["visible_steps"] = [
                    i
                    for i, r in enumerate(requests, 1)
                    if i >= step
                    and any(
                        m["role"] == "user" and e["text"] in texts(m)
                        for m in r["messages"]
                    )
                ]
                e["unit"] = "skill"
            run["gaps"].append(
                "Skill body exposure only. Catalog effects and publisher unverified."
            )
            boundaries[s] = dict(
                fragments=len(mem),
                items=len(mem),
                chars=sum(len(e["text"]) for e in mem),
                units=["skill"] if mem else [],
                source="skill_receipts",
                hashes=[sha256(e["text"].encode()).hexdigest() for e in mem],
            )
            continue
        if any(
            e["origin"] != "injection" or e["visible_steps"] != visible for e in mem
        ):
            raise ValueError("unverified exposure")
        if bool(mem) != bool(payload) or (not payload and rec.get("injected_tokens")):
            raise ValueError("missing injection")
        parts, source = recover(method, payload, result, folder, online)
        if source.startswith("ambiguous"):
            run["gaps"].append(
                "Native item boundaries unresolved. Do not infer item-level changes."
            )
        run["events"] = [
            dict(
                e,
                id=f"{s}m{i}",
                kind="memory",
                origin="injection",
                step=1,
                visible_steps=visible,
            )
            for i, e in enumerate(parts, 1)
        ] + [e for e in events if e["kind"] != "memory"]
        boundaries[s] = dict(
            fragments=len(mem),
            items=len(parts),
            injected_items=rec["injected_items"],
            chars=len(payload),
            sha256=sha256(payload.encode()).hexdigest(),
            units=sorted({e["unit"] for e in parts}),
            source=source,
            partial=sum(e["partial"] for e in parts),
            reconstructed=legacy,
        )
    meta["boundaries"] = boundaries
    item["case"] = fresh["case"]
    return item
