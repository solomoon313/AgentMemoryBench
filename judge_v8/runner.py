import json
import subprocess
import time
from types import SimpleNamespace


from .judge import Judge

MODEL = "Qwen/Qwen3.8-27B"


class Session:
    def __init__(self, judge):
        self.judge = judge
        self.messages = [
            dict(role="system", content=judge.system),
            dict(role="user", content=judge.user),
        ]
        self.tools = [
            dict(
                type="function",
                function=dict(
                    name=t["name"],
                    description=t["description"],
                    parameters=t["inputSchema"],
                ),
            )
            for t in judge.tools
        ]
        self.turns = []
        self.calls = []
        self.start = time.monotonic()

    def call_tool(self, name, **args):
        n = len(self.calls) + 1
        if n > 24:
            raise ValueError("Budget exhausted. Stop.")
        try:
            result = self.judge.call(name, args)
        except ValueError as exc:
            result = dict(accepted=False, error=str(exc))
        text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        elapsed = round(time.monotonic() - self.start, 2)
        self.calls.append(
            dict(
                seconds=elapsed,
                tool=name,
                args=args,
                chars=len(text),
                error=result.get("error"),
            )
        )
        print(
            f"+{elapsed}s MCP {n} {name} chars={len(text)}",
            result.get("error", "ok"),
            flush=True,
        )
        msg = dict(role="tool", tool_call_id=str(n), content=text)
        self.turns.append(
            dict(
                action=dict(tool_calls=[dict(id=str(n))]),
                response=dict(finish=False, messages=[msg]),
            )
        )
        return SimpleNamespace(finish=False)


def run(item, args, *, judge_cls=Judge, variant="v8", receipt_hook=None):
    from agentmemorybench.agents.claude_code import run_claude, check_result

    judge = judge_cls(item)
    session = Session(judge)
    trace = {}
    row = dict(
        id=item["id"],
        variant=variant,
        meta=item["meta"],
        mapping=judge.mapping,
        calls=session.calls,
    )
    print("START", variant, item["id"], flush=True)
    try:
        cli = run_claude(
            session,
            model=MODEL,
            effort=args.effort,
            executable=args.claude,
            timeout=args.timeout,
            trace=trace,
        )
        row["usage"] = cli.get("usage")
        check_result(cli)
        if not judge.verdict:
            row["error"] = "Missing accepted commit_attribution"
    except subprocess.TimeoutExpired:
        row["error"] = "CLI timeout"
    except (RuntimeError, OSError, ValueError) as exc:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    row["seconds"] = round(time.monotonic() - session.start, 2)
    row["turns"] = [
        {k: t.get(k) for k in ("http_status", "stop_reason", "usage", "capture_error")}
        for t in trace.get("turns", [])
    ]
    row["lock"] = judge.lock
    row["requested_effort"] = args.effort
    row["wire_effort"] = (trace.get("initial", {}).get("output_config") or {}).get("effort")
    if judge.verdict:
        if "error" in row:
            row["post_commit_error"] = row.pop("error")
        row["verdict"] = judge.verdict
    if receipt_hook is not None:
        receipt_hook(row, trace, session)
    return row
