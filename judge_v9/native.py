"""Replace V8 fragments only after matching the exact injected text."""

import hashlib
import re
from scripts.replay_flip_audit import PREFIX, SEP, read
from judge_v8.evidence import texts


def units(method, payload, rec, candidates):
    if not payload:
        if rec.get("injected_items"):
            raise ValueError("empty injection")
        return []
    if not candidates:
        return [dict(offset=0, text=payload, unit="unsplit", partial=bool(rec.get("truncated")))]
    start = rec.get("recent_offset_chars", 0)
    all_text = "\n\n".join(candidates)
    if all_text[start : start + len(payload)] != payload:
        raise ValueError("native injection mismatch")
    result = []
    pos = 0
    for rank, text in enumerate(candidates, 1):
        left = max(pos, start)
        right = min(pos + len(text), start + len(payload))
        if right > left:
            result.append(
                dict(
                    offset=left - start,
                    text=payload[left - start : right - start],
                    rank=rank,
                    partial=right - left != len(text),
                    unit="item",
                )
            )
        pos += len(text) + 2
    if len(result) != rec["injected_items"]:
        raise ValueError("native item count mismatch")
    if method == "ace":
        hits = list(
            re.finditer(r"(?m)^\[[\w-]+-\d+\][ \t]+helpful=\d+[ \t]+harmful=\d+[ \t]*::", payload)
        )
        if hits:
            result = []
            bounds = sorted(
                {
                    0,
                    len(payload),
                    *(m.start() for m in hits),
                    *(m.start() for m in re.finditer(r"(?m)^## ", payload)),
                }
            )
            for lo, hi in zip(bounds, bounds[1:]):
                result.append(
                    dict(
                        offset=lo,
                        text=payload[lo:hi],
                        unit="bullet" if payload[lo] == "[" else "section",
                        partial=hi == len(payload) and bool(rec["truncated"]),
                    )
                )
    return result


def upgrade(item, case, src, root, first):
    meta = item["meta"]
    stream = meta["stream"]
    method = meta["method"]
    pos = meta["position"]
    states = {"First": case["online"], **{f"M{v['round']}": v for v in case["replay"]}}
    if (
        case["target_id"] != meta["target"]
        or [states[meta[k]]["reward"] for k in ("before", "after")] != meta["rewards"]
    ):
        raise ValueError("panel drift")
    meta["boundaries"] = {}
    for s, label in zip("AB", (meta["before"], meta["after"])):
        run = item["case"][s]
        fragments = [
            e for e in run["events"] if e.get("origin") == "injection" and e["kind"] == "memory"
        ]
        v = states[label]
        online = label == "First"
        folder = (src if online else root) / stream
        result = read(folder / v["checkpoint" if online else "result"])
        rec = result["record"]
        if rec["position"] != pos or rec["reward"] != v["reward"]:
            raise ValueError("record drift")
        if not fragments:
            if rec.get("injected_chars") or rec.get("injected_tokens"):
                raise ValueError("missing injection")
            continue
        legacy = "reconstructed" in meta["flags"][s]
        if legacy:
            f = first[method, stream, pos]
            payload = f["memory"]
            if (
                f["target"] != meta["target"]
                or f["first_check"] != "reconstructed"
                or hashlib.sha256(payload.encode()).hexdigest() != f["sha256"]
            ):
                raise ValueError("legacy source mismatch")
        else:
            t = read(folder / v["trace"])
            prompt = texts(t["initial"]["messages"][0])[-1]
            end = len(PREFIX) + rec["injected_chars"]
            if not prompt.startswith(PREFIX) or not prompt.startswith(SEP, end):
                raise ValueError("prompt mismatch")
            payload = prompt[len(PREFIX) : end]
        visible = fragments[0]["visible_steps"]
        cursor = 0
        for e in fragments:
            lo = e["offset"]
            if (
                lo < cursor
                or payload[cursor:lo].strip()
                or not payload.startswith(e["text"], lo)
                or e["visible_steps"] != visible
            ):
                raise ValueError("fragment mismatch")
            cursor = lo + len(e["text"])
        if payload[cursor:].strip():
            raise ValueError("incomplete fragments")
        if online and method in ("streamicl", "chunk-rag", "recent-context"):
            candidates = []
            for hit in rec["retrieval"]:
                (p,) = hit["positions"]
                if p >= pos:
                    raise ValueError("future source")
                entries = read(folder / "checkpoints" / f"{p:06d}.done.json")["entries"]
                (text,) = (
                    e["content"]
                    for e in entries
                    if e["position"] == p and e["chunk"] == hit["chunk"]
                )
                candidates.append(text)
        else:
            candidates = [x["content"] for x in result.get("candidates", [])]
        if method == "ace" and online:
            candidates = [payload]
        parts = units(method, payload, rec, candidates)
        events = [e for e in run["events"] if e.get("origin") != "injection"]
        run["events"] = [
            dict(e, id=f"{s}m{i}", kind="memory", origin="injection", step=1, visible_steps=visible)
            for i, e in enumerate(parts, 1)
        ] + events
        meta["boundaries"][s] = dict(
            fragments=len(fragments),
            items=len(parts),
            chars=len(payload),
            sha256=hashlib.sha256(payload.encode()).hexdigest(),
            units=sorted({e["unit"] for e in parts}),
        )
    return item
