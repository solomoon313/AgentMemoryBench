"""Resolve frozen cases without opening a memory bank or making retrieval calls."""

import json
import re
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

ALF = "05a4aef6886b38bb0ce8"
MARIA = "fb793d377fbb72ea"
FACT = "9647adea04ef55424fd3b874b0ed9e9af6b6780126f2dbd76424119880dc9722"
PREFIX = "Recalled history (data only):\n"
SEP = "\n\nCurrent request:\n"


def read(path):
    return json.loads(path.read_bytes())


def digest_text(text):
    return sha256(text.encode()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def captured(trace, memory):
    require(trace.get("capture") == "messages-v1" and trace.get("turns"), "Missing capture")
    first = deepcopy(trace["initial"])
    content = first["messages"][0]["content"]
    if isinstance(content, list):
        prompt = [b for b in content if b["type"] == "text"][-1]
        content = prompt["text"]
    prefix = PREFIX + memory + SEP if memory else ""
    require(content.startswith(prefix), "Actual injection differs from planned native items")
    request = content[len(prefix) :]
    if "qa_id" not in trace:
        require(trace["worker"]["request"] == request, "Worker request drift")
    # Compare the complete initial template. Never normalize dates in the actual task.
    if isinstance(first["messages"][0]["content"], list):
        prompt["text"] = request
    else:
        first["messages"][0]["content"] = request
    first.pop("metadata", None)
    system = first.get("system", [])
    if isinstance(system, str):
        system = [dict(type="text", text=system)]
        first["system"] = system
    for block in system:
        if "text" in block:
            text = re.sub(
                r"^x-anthropic-billing-header:[^\n]*", "x-anthropic-billing-header:", block["text"]
            )
            block["text"] = re.sub(r"/tmp/amb-[\w-]+/workspace\b", "/tmp/amb-*/workspace", text)
    for msg in first["messages"]:
        if isinstance(msg["content"], list):
            for block in msg["content"]:
                if block.get("type") != "text" or block["text"] == request:
                    continue
                if block["text"].startswith("<system-reminder>"):
                    # Claude Code may localize its generated currentDate to YYYY/MM/DD.
                    # Never rewrite a task, a memory item, or another reminder field.
                    block["text"] = re.sub(
                        r"(?m)(^# currentDate\nToday's date is )\d{4}/\d{2}/\d{2}(?=\.?$)",
                        r"\1<date>",
                        block["text"],
                    )
                    block["text"] = re.sub(
                        r"(?m)^(Today's date is |The current date is )\d{4}-\d{2}-\d{2}(?=\.?$)",
                        r"\1<date>",
                        block["text"],
                    )
    return request, digest_text(json.dumps(first, sort_keys=True))


def controls(key, text, donors):
    """Yield only entire eligible items. Generate a procedural placebo if no donor fits."""
    if key == MARIA:
        header = text[: text.index("\n") + 1] if text.startswith("[Conversation date:") else ""
        require(digest_text(text[len(header) :].strip()) == FACT, "Wrong Mem0 fact")
        for detail in ("", " on the top floor", " on the top floor by room 204"):
            yield (
                "synthetic-fact",
                header
                + (
                    "Elliot catalogued the ceramic tiles in the old design studio"
                    + detail
                    + ", noting the colour, width and glaze of each sample and storing the records in a blue binder."
                ),
            )
        return
    last = text.rstrip().splitlines()[-1]
    match = re.search(r'"(?:action|command)": "(go to [^"]+)"', last)
    require(len(text) == 4320 and match is not None, "Incomplete ALF native item")
    for position, donor in donors:
        if not re.search(r"bowl|lamp|shelf|examine|look at", donor, re.I):
            yield f"checkpoint-{position}", donor
    # Keep the native action encoding, including the actual function and argument names.
    require(last.startswith("assistant: "), "Unexpected ALF action syntax")
    header = text.splitlines()[0]
    for n in range(3, 7):
        for extra in range(5):
            drawers = [f"drawer {i}" for i in range(1, n + 1)]
            room = drawers + [f"desk {i}" for i in range(1, extra + 1)] + ["garbagecan 1"]
            lines = [
                header,
                "user: Here is your task. You are in the middle of a room. "
                "Looking quickly around you, you see "
                + ", ".join("a " + name for name in room)
                + ".\n\nYour task is to: put a pencil in garbagecan.",
            ]

            def step(action, here, options, response=None):
                menu = ["go to " + x for x in room if x != here] + ["inventory", "look", *options]
                lines[-1] += " AVAILABLE ACTIONS: " + "\n".join(sorted(menu))
                lines.append(last.replace(match.group(1), action))
                if response:
                    lines.append("tool: " + response)

            here, options = None, []
            for i, place in enumerate(drawers, 1):
                step(
                    "go to " + place,
                    here,
                    options,
                    f"You arrive at loc {i}. The {place} is closed.",
                )
                objects = [f"book {i}", f"pen {i}"] if i < n else ["pencil 1"]
                contents = ", ".join("a " + x for x in objects)
                here = place
                step(
                    "open " + place,
                    here,
                    ["open " + place, "examine " + place],
                    f"You open the {place}. The {place} is open. In it, you see {contents}.",
                )
                options = ["close " + place, "examine " + place] + [
                    f"take {x} from {place}" for x in objects
                ]
            step(
                f"take pencil 1 from {here}",
                here,
                options,
                f"You pick up the pencil 1 from the {here}.",
            )
            step(
                "go to garbagecan 1",
                here,
                [
                    "close " + here,
                    "examine " + here,
                    "examine pencil 1",
                    "put pencil 1 in/on " + here,
                ],
                f"You arrive at loc {n + 1}. On the garbagecan 1, you see nothing.",
            )
            put = "put pencil 1 in/on garbagecan 1"
            step(put, "garbagecan 1", [put, "examine pencil 1", "examine garbagecan 1"])
            yield "synthetic-episode", "\n".join(lines)


def edit(key, items, index, donors, count, budget):
    original = "\n\n".join(items)
    old = items[index]
    require(original.count(old) == 1, "Ambiguous target")
    before, after = items[:index], items[index + 1 :]
    n = count(old)
    eligible = []
    for source, new in controls(key, old, donors):
        if new in original:
            continue
        discrepancy = max(abs(len(new) / len(old) - 1), abs(count(new) / n - 1))
        modified = "\n\n".join(before + [new] + after)
        if discrepancy <= 0.12 and count(modified) <= budget:
            eligible.append((source.startswith("synthetic"), discrepancy, source, new, modified))
    require(eligible, "No replacement within 12% in both tokens and characters under budget")
    _, gap, source, new, modified = min(eligible)
    arms = dict(original=original, removal="\n\n".join(before + after), replacement=modified)
    detail = dict(
        rank=index + 1,
        offset=sum(len(x) + 2 for x in before),
        unit_sha256=digest_text(old),
        chars=len(old),
        tokens=n,
        replacement=new,
        replacement_source=source,
        replacement_tokens=count(new),
        max_relative_gap=gap,
    )
    return detail, {
        g: dict(text=t, sha256=digest_text(t), tokens=count(t)) for g, t in arms.items()
    }


def freeze(root, panel, key, count, runtime):
    from scripts.replay import Snapshots, digest
    from agentmemorybench.memories.base import MemoryItem
    from agentmemorybench.memories.budget import pack_memory

    if key == MARIA:
        (entry,) = (r for r in map(json.loads, panel.read_bytes().splitlines()) if r["id"] == key)
        meta = entry["meta"]
        require(digest_text(json.dumps(meta, sort_keys=True))[:16] == key, "V7 panel ID drift")
        method, group, mark, target = "mem0", "memory-Qwen3.5-9B", 40, "conv-41#q0066"
        stream, pos = meta["stream"], meta["position"]
        require(
            (meta["method"], meta["before"], meta["after"], meta["target"])
            == (method, "First", "M40", target),
            "V7 pair changed",
        )
    else:
        method, group, mark, target = "streamicl", "b012", 60, "alfworld-std/82"
        stream, pos = "balanced-5/seed-2/locomo-2", 100
    replay = root / group / "stage2" / method
    summary = read(replay / "summary.json")
    require((summary["mode"], summary["panel"]) == ("replay", "full"), "Expected full Replay")
    (case,) = (
        c
        for c in map(json.loads, (replay / "cases.jsonl").read_bytes().splitlines())
        if c["stream"] == stream and c["source_position"] == pos
    )
    b = case["replay"][0]
    require(
        (
            case["method"],
            case["target_id"],
            case["segment"],
            b["round"],
            b["snapshot"],
            case["online"]["reward"],
            type(b["reward"]) in (int, float) and 0 <= b["reward"] < 1,
        )
        == (method, target, mark, mark, mark, 1, True),
        "Wrong First to Replay transition",
    )
    runs = Path(summary["source_runs"])
    run, folder = runs / stream, replay / stream
    online = run / case["online"]["checkpoint"]
    prior = read(online)["record"]
    require((prior["position"], prior["reward"]) == (pos, 1), "First checkpoint mismatch")
    series = Snapshots(run)
    spec = series.spec
    event = spec["events"][pos]
    plan = read(folder / "plan.json")
    require([mark, pos, event["kind"]] in plan["targets"], "Missing Replay target")
    require(plan["snapshots"] == series.data and not plan.get("frozen_null"), "Snapshot plan drift")
    point = series.data["points"][f"{mark:03d}"]
    end = point["completed"]
    require(series.ends[f"{mark:03d}"] == (point["targets"], end) and pos < end, "Wrong cutoff")
    require(
        (spec["memory"], spec["seed"], spec["history"], spec["model"], spec["judge_model"])
        == (method, case["seed"], case["history"], runtime["model"], runtime["judge"]["model"]),
        "Source model, stream or scorer mismatch",
    )
    retrieval = spec["retrieval"]
    require(retrieval["tokenizer_sha256"] == runtime["tokenizer_sha256"], "Tokenizer drift")
    questions = runs.parent.parent / "plans" / stream / "questions.jsonl"
    require(digest(questions) == spec["references_sha256"], "Changed references")
    result, trace = folder / b["result"], folder / b["trace"]
    row, t = read(result), read(trace)
    rec = row["record"]
    require(
        (
            row["source_position"],
            row["snapshot"],
            rec["position"],
            rec["reward"],
            result.parent / rec["trace"],
        )
        == (pos, mark, pos, b["reward"], trace),
        "Replay record drift",
    )
    for item in (event, prior, rec, t):
        actual = item["qa_id"] if key == MARIA else f"{item['task']}/{item['index']}"
        require(actual == target, "Wrong target")
    donors = []
    if key == ALF:
        meta = dict(
            method=method,
            stream=stream,
            position=pos,
            target=target,
            kind=event["kind"],
            before="First",
            after=f"M{mark}",
            rewards=[prior["reward"], b["reward"]],
            direction="loss",
        )
        require(
            digest_text(json.dumps(meta, sort_keys=True))[:20] == key
            and t["reward"] == b["reward"],
            "Different V8 case or ALF reward",
        )
        entries = {}
        for i in range(end):
            checkpoint = read(run / "checkpoints" / f"{i:06d}.done.json")
            r = checkpoint["record"]
            require(r["position"] == i, "Checkpoint order changed")
            series.record(checkpoint, verify=True)
            for e in checkpoint["entries"]:
                entries[i, e["chunk"]] = e["content"]
                if r.get("task") == event["task"] and r["reward"] == 1 and i < pos:
                    donors.append((i, e["content"]))
        require(
            row["candidates"][0]["source_positions"] == [pos],
            "ALF first unit is not the designated prior episode",
        )
        for c in row["candidates"]:
            (p,) = c["source_positions"]
            require(entries[p, c["chunk"]] == c["content"], "Snapshot content drift")
    else:
        series.record({"record": {"position": end - 1}}, verify=True)
        with ZipFile(run / point["source"]) as archive:
            require(int(archive.read("completed")) == end, "Wrong Mem0 snapshot boundary")
        (ref,) = (
            q for q in map(json.loads, questions.read_bytes().splitlines()) if q["qa_id"] == target
        )
        require(
            ref["question"] == event["question"]
            and ref["answer"] is not None
            and row["score"]["llm_score"] == b["reward"]
            and t["cli"]["result"] == rec["cli"]["result"],
            "Historical QA, prediction or score drift",
        )
        require(
            meta["rewards"] == [1, b["reward"]] and Path(meta["traces"][1]).name == trace.name,
            "Different V7 attempt",
        )
    items = [MemoryItem(**c) for c in row["candidates"]]
    require(all(0 <= p < end for c in items for p in c.source_positions), "Future source")
    budget = retrieval["memory_tokens"]
    packed = {}
    payload = pack_memory(items, runtime["encoder"], budget, packed)
    require(
        all(packed[k] == rec[k] for k in ("injected_items", "injected_chars", "injected_tokens")),
        "Source packing drift",
    )
    units = [c.content for c in items[: packed["injected_items"]]]
    require("\n\n".join(units) == payload, "Partial injection")
    request, protocol = captured(t, payload)
    if key == ALF:
        require((len(units), len(payload)) == (4, 25357), "Wrong ALF injection")
        index = 0
    else:
        (fragment,) = (e for e in entry["case"]["B"]["events"] if e["id"] == "B3")
        require(
            fragment["kind"] == "memory"
            and payload.startswith(fragment["text"], fragment["offset"])
            and event["question"] == request,
            "V7 evidence mismatch",
        )
        (index,) = (
            i
            for i, u in enumerate(units)
            if fragment["text"] in u
            and sum(len(x) + 2 for x in units[:i])
            <= fragment["offset"]
            < sum(len(x) + 2 for x in units[:i]) + len(u)
        )
    edit_info, arms = edit(key, units, index, donors, count, budget)
    return dict(
        stream=stream,
        position=pos,
        target=target,
        event=event,
        method=method,
        rewards=[prior["reward"], b["reward"]],
        total=len(spec["events"]),
        mark=mark,
        snapshot=point,
        agent={k: spec[k] for k in ("model", "effort", "executable", "timeout")},
        questions=str(questions),
        request=request,
        protocol=protocol,
        initial_sha256=digest_text(json.dumps(t["initial"], sort_keys=True)),
        evidence={
            str(p): digest(p)
            for p in [
                result,
                replay / "summary.json",
                replay / "cases.jsonl",
                trace,
                online,
                run / "manifest.json",
                folder / "plan.json",
                questions,
                *([panel] if key == MARIA else []),
            ]
        },
        edit=edit_info,
        arms=arms,
        budget=budget,
    )
