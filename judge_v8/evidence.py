"""Prepare independent First/Replay pairs. Expose only model-visible data to MCP."""

from collections import Counter
import hashlib
import json

from agentmemorybench.environments.session import GRADED_STATUSES, tool_observations
from agentmemorybench.tracing.messages import model_requests
from scripts.replay_flip_audit import PREFIX, SEP, PRICE, read
from scripts.review_history import inspect_history


def texts(msg):
    data = msg["content"]
    if isinstance(data, str):
        return [data]
    return [x["text"] for x in data if x["type"] == "text"]


def rejected_attempts(trace, requests, worker):
    """Find attempts with explicit error receipts absent from the Worker sequence."""
    calls = []
    errors = {}
    for step, turn in enumerate(trace["turns"], 1):
        content = (turn.get("action") or {}).get("content")
        if not isinstance(content, list):
            continue
        for b in content:
            if b["type"] != "tool_use" or b["name"] == "Skill":
                continue
            key = b["id"]
            calls.append((key, b["name"].removeprefix("mcp__amb__"), b["input"]))
            if step >= len(requests):
                continue
            receipts = [
                r
                for msg in requests[step]["messages"]
                if isinstance(msg["content"], list)
                for r in msg["content"]
                if r.get("type") == "tool_result" and r.get("tool_use_id") == key
            ]
            if len(receipts) == 1 and receipts[0].get("is_error") is True:
                errors[key] = "\n".join(texts(receipts[0]))
    actual = [
        (fn["name"], json.loads(fn["arguments"]))
        for w in worker
        for tool in w["action"].get("tool_calls", [])
        for fn in [tool["function"]]
    ]
    if len(calls) <= len(actual) or not errors:
        return {}
    if len({k for k, _, _ in calls}) != len(calls):
        raise ValueError("repeated tool ID")
    if [(n, a) for k, n, a in calls if k not in errors] != actual:
        raise ValueError("unresolved tool sequence")
    return errors


def missing_receipt(trace, requests, worker, step, call):
    """Recover only what the model saw. A tool error says nothing about state changes."""
    calls = [
        (i, b)
        for i, turn in enumerate(trace["turns"], 1)
        for b in (turn.get("action") or {}).get("content") or []
        if isinstance(b, dict) and b.get("type") == "tool_use"
    ]
    if len(calls) != len(worker) or len({b["id"] for _, b in calls}) != len(calls):
        raise ValueError("ambiguous worker alignment")
    for (_, b), w in zip(calls, worker):
        tools = w["action"].get("tool_calls", [])
        if len(tools) != 1:
            raise ValueError("ambiguous worker action")
        fn = tools[0]["function"]
        if b["name"].removeprefix("mcp__amb__") != fn["name"] or b["input"] != json.loads(
            fn["arguments"]
        ):
            raise ValueError("worker action mismatch")
    if not worker[-1].get("response", {}).get("finish") or step >= len(requests):
        raise ValueError("no verified terminal after gap")
    receipts = [
        b
        for msg in requests[step]["messages"]
        if msg.get("role") == "user" and isinstance(msg["content"], list)
        for b in msg["content"]
        if b.get("type") == "tool_result" and b.get("tool_use_id") == call["id"]
    ]
    if len(receipts) != 1 or receipts[0].get("is_error") is not True:
        raise ValueError("unverified next-request error")
    text = "\n".join(texts(receipts[0]))
    if not text.strip():
        raise ValueError("empty error receipt")
    return text


def side(c, v, folder, legacy, *, recheck=False):
    pos = c["source_position"]
    rec = read(folder / (v["result"] if "round" in v else v["checkpoint"]))["record"]
    qa = c["kind"] == "qa"
    target = rec["qa_id"] if qa else f"{rec['task']}/{rec['index']}"
    if target != c["target_id"] or rec["position"] != pos or rec["reward"] != v["reward"]:
        raise ValueError("record mismatch")
    trace = read(folder / v["trace"]) if v.get("trace") else {}
    events = []
    flags = []

    def add(kind, step, text, **extra):
        events.append(dict(kind=kind, step=step, text=text, **extra))

    if legacy is not None:
        memory = legacy["memory"]
        if (
            legacy["first_check"] != "reconstructed"
            or legacy["target"] != target
            or legacy["rewards"] != [v["reward"], c["replay"][0]["reward"]]
            or legacy["mark"] != c["segment"]
            or legacy["injected_tokens"] != rec["injected_tokens"]
            or hashlib.sha256(memory.encode()).hexdigest() != legacy["sha256"]
        ):
            raise ValueError("unverified reconstruction")
        question = legacy["question"]
        flags.append("reconstructed")
        if qa:
            if legacy["answer"] != rec["cli"]["result"]:
                raise ValueError("answer mismatch")
        elif (
            legacy["trace"] != v["trace"] or question != trace["initial"]["messages"][-1]["content"]
        ):
            raise ValueError("legacy trace mismatch")
        visible = [1]
    else:
        if trace.get("capture") != "messages-v1" or not trace.get("turns"):
            raise ValueError("missing capture")
        requests = list(model_requests(trace))
        prompt = texts(requests[0]["messages"][0])[-1]
        n = rec.get("injected_chars") or 0
        memory = ""
        if n:
            end = len(PREFIX) + n
            if not prompt.startswith(PREFIX) or not prompt.startswith(SEP, end):
                raise ValueError("boundary mismatch")
            memory = prompt[len(PREFIX) : end]
            prompt = prompt[end + len(SEP) :]
        elif prompt.startswith(PREFIX):
            raise ValueError("unaccounted injection")
        question = prompt if qa else trace["worker"]["request"]
        if not question or not prompt.endswith(question):
            raise ValueError("request mismatch")
        visible = [
            i
            for i, r in enumerate(requests, 1)
            if any(t.startswith(PREFIX + memory + SEP) for t in texts(r["messages"][0]))
        ]
        if any((t.get("response") or {}).get("replace_history") for t in trace["turns"]):
            flags.append("history_replaced")
            if not qa and c["method"] != "xskill" and not (trace.get("cli") or {}).get("is_error"):
                if inspect_history(trace, n)["check"] != "linked":
                    raise ValueError("unverified history change")
    offset = 0
    for part in memory.split("\n\n"):
        if part.strip():
            add("memory", 1, part, offset=offset, visible_steps=visible, origin="injection")
        offset += len(part) + 2
    if qa and legacy:
        add("answer", 1, legacy["answer"])
        return question, events, flags
    if qa:
        if trace["qa_id"] != target or rec["cli"].get("is_error"):
            raise ValueError("invalid QA")
        worker = []
    else:
        if f"{trace['task']}/{trace['index']}" != target or trace["reward"] != v["reward"]:
            raise ValueError("wrong episode")
        worker = (trace if legacy else trace["worker"])["turns"]
    if legacy:
        for i, t in enumerate(worker, 1):
            a = t["action"]
            if a.get("tool_calls"):
                fn = a["tool_calls"][0]["function"]
                add(
                    "action",
                    i,
                    json.dumps([fn["name"], json.loads(fn["arguments"])], ensure_ascii=False),
                )
                for obs in tool_observations(t):
                    add("observation", i, obs["content"])
            else:
                add("answer", i, a["content"])
        if recheck and trace.get("status") == "agent stopped early":
            cli = trace.get("cli") or {}
            text = cli.get("result", "")
            if (
                not text.strip()
                or cli.get("exit_code") != 0
                or cli.get("is_error")
                or trace.get("error")
                or not worker
                or worker[-1]["response"]["finish"]
                or rec["status"] != trace["status"]
                or rec["actions"] != len(worker)
            ):
                raise ValueError("unverified legacy exit")
            if worker[-1]["action"].get("tool_calls"):
                add("answer", len(worker) + 1, text)
                flags.append("legacy_cli_text")
            elif events[-1]["text"].strip() == text.strip():
                flags.append("legacy_text_match")
            else:
                raise ValueError("legacy text disagreement")
    else:
        rejected = rejected_attempts(trace, requests, worker) if recheck and not qa else {}
        used = 0
        terminal = False
        for i, t in enumerate(trace["turns"], 1):
            if terminal:
                break
            if i > len(requests) or t.get("capture_error") or not t.get("action"):
                raise ValueError("capture gap before terminal")
            a = t["action"]
            content = a["content"]
            calls = (
                [] if isinstance(content, str) else [b for b in content if b["type"] == "tool_use"]
            )
            if calls:
                for text in texts(a):
                    if text.strip():
                        add("statement", i, text)
            if not calls:
                answer = "\n".join(texts(a)).strip()
                if not answer:
                    raise ValueError("empty text decision")
                add("answer", i, answer)
                if not qa and used < len(worker) and not worker[used]["action"].get("tool_calls"):
                    if worker[used]["action"]["content"].strip() != answer:
                        raise ValueError("worker text mismatch")
                    used += 1
                continue
            for b in calls:
                name = b["name"].removeprefix("mcp__amb__")
                if name == "Skill":
                    if i >= len(requests):
                        raise ValueError("missing skill result")
                    results = [
                        block
                        for msg in requests[i]["messages"]
                        if isinstance(msg["content"], list)
                        for block in msg["content"]
                        if block.get("type") == "tool_result"
                        and block.get("tool_use_id") == b["id"]
                    ]
                    if len(results) != 1 or results[0].get("is_error"):
                        raise ValueError("skill receipt missing")
                    body = [
                        x
                        for msg in requests[i]["messages"]
                        for x in texts(msg)
                        if x.startswith("Base directory for this skill:")
                    ]
                    old = [
                        x
                        for msg in requests[i - 1]["messages"]
                        for x in texts(msg)
                        if x.startswith("Base directory for this skill:")
                    ]
                    new = list((Counter(body) - Counter(old)).elements())
                    if len(calls) != 1 or len(new) != 1:
                        raise ValueError("ambiguous skill exposure")
                    add("action", i, json.dumps([name, b["input"]]))
                    steps = [
                        j
                        for j, r in enumerate(requests, 1)
                        if j > i and any(new[0] in texts(msg) for msg in r["messages"])
                    ]
                    add(
                        "memory",
                        i + 1,
                        new[0],
                        visible_steps=steps,
                        origin="skill",
                        skill=b["input"].get("skill"),
                    )
                    continue
                if rejected and b["id"] in rejected:
                    add(
                        "action",
                        i,
                        json.dumps([name, b["input"]], ensure_ascii=False),
                        attempted_only=True,
                    )
                    add("observation", i, "Tool error receipt: " + rejected[b["id"]])
                    flags.append("error_receipt")
                    continue
                if used >= len(worker):
                    raise ValueError("unmatched tool call")
                w = worker[used]
                fn = w["action"]["tool_calls"][0]["function"]
                if name != fn["name"] or b["input"] != json.loads(fn["arguments"]):
                    raise ValueError("worker action mismatch")
                used += 1
                add("action", i, json.dumps([name, b["input"]], ensure_ascii=False))
                if recheck and "response" not in w:
                    error = missing_receipt(trace, requests, worker, i, b)
                    add(
                        "observation",
                        i,
                        "Tool error receipt (Worker response missing): " + error,
                        origin="model_error_receipt",
                        worker_step=used,
                    )
                    flags.append("worker_response_gap")
                    continue
                if w["response"]["finish"]:
                    terminal = True
                    break
                for msg in tool_observations(w):
                    add("observation", i, msg["content"])
        if used != len(worker):
            raise ValueError("unmatched worker actions")
        if qa and (
            not events
            or events[-1]["kind"] != "answer"
            or events[-1]["text"] != rec["cli"]["result"].strip()
        ):
            raise ValueError("QA text mismatch")
    if not qa:
        if not any(e["kind"] in ("action", "answer") for e in events):
            raise ValueError("no decision")
        final = worker[-1]["response"] if worker else {}
        if final.get("finish"):
            if (
                final["status"] not in GRADED_STATUSES
                or final["reward"] != v["reward"]
                or final["status"] != trace["status"]
            ):
                raise ValueError("terminal mismatch")
            if (trace.get("cli") or {}).get("is_error") or trace.get("error"):
                flags.append("post_terminal_error")
            outcome = "Episode finished. Stop calling tools."
        elif (
            trace["status"] == "agent stopped early"
            and v["reward"] == 0
            and events
            and events[-1]["kind"] == "answer"
            and not (trace.get("cli") or {}).get("is_error")
        ):
            flags.append("text_exit")
            events[-1]["text_exit"] = True
            answer = events[-1]["text"]
            if recheck and legacy:
                answer = answer.strip()
            if answer != (trace.get("cli") or {}).get("result", "").strip():
                raise ValueError("unmatched text exit")
            outcome = "Text exit. No further environment action occurred."
        else:
            raise ValueError("no trustworthy terminal")
        add("observation", events[-1]["step"], outcome)
    return question, events, flags


def pair(c, a, b, src, root, first, *, recheck=False):
    slug = c["stream"]
    before = "First" if "round" not in a else f"M{a['round']}"
    meta = dict(
        method=c["method"],
        stream=slug,
        position=c["source_position"],
        target=c["target_id"],
        kind=c["kind"],
        before=before,
        after=f"M{b['round']}",
        rewards=[a["reward"], b["reward"]],
        direction="gain" if b["reward"] == 1 else "loss",
    )
    cid = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:20]
    case = {}
    questions = {}
    meta["flags"] = {}
    try:
        for s, v in zip("AB", (a, b)):
            online = "round" not in v
            key = (root.name, slug, c["source_position"])
            legacy = first.get(key) if online and root.name in ("streamicl", "chunk-rag") else None
            q, events, flags = side(c, v, (src if online else root) / slug, legacy, recheck=recheck)
            questions[s] = q
            meta["flags"][s] = flags
            gaps = (
                ["Only first-step exposure verified"]
                if "reconstructed" in flags
                and c["kind"] == "execution"
                and any(e["kind"] == "memory" for e in events)
                and any(e["step"] > 1 for e in events)
                else []
            )
            if "worker_response_gap" in flags:
                gaps.extend(
                    f"Turn {e['step']}: tool error visible, Worker response missing. "
                    "Execution and state change unknown. Abstain if the decision relies on them."
                    for e in events
                    if e.get("origin") == "model_error_receipt"
                )
            case[s] = dict(reward=int(v["reward"] == 1), events=events, gaps=gaps)
        meta["task_mismatch"] = questions["A"] != questions["B"]
        case["task"] = questions["A"]
        if meta["task_mismatch"]:
            if not meta["target"].startswith("webshop-std/") or PRICE.sub(
                "_", questions["A"]
            ) != PRICE.sub("_", questions["B"]):
                raise ValueError("different task")
            case["task"] = "See each side's step 0 instruction."
            for s in "AB":
                case[s]["events"].insert(0, dict(kind="observation", step=0, text=questions[s]))
        for s in "AB":
            for i, e in enumerate(case[s]["events"], 1):
                e["id"] = s + str(i)
    except (ValueError, OSError, KeyError, IndexError, TypeError, AttributeError) as exc:
        return dict(
            id=cid,
            meta=meta,
            review=str(exc)[:120] if type(exc) is ValueError else type(exc).__name__,
        )
    return dict(id=cid, meta=meta, case=case)
