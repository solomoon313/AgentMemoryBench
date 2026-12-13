"""Run one DBBench episode using a single Claude Code process."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from ..environments import Controller, Session
from ..environments.controller import DEFAULT_URL
from .mcp_server import serve_tools


def run_claude(
    session: Session, *, model: str, effort: str, executable: str, timeout: float
) -> dict:
    system, question = session.messages
    if (system["role"], question["role"]) != ("system", "user"):
        raise ValueError("Expected the DB worker's system instructions and user question")

    with TemporaryDirectory(prefix="amb-") as tmp, serve_tools(session) as url:
        root = Path(tmp)
        workspace = root / "workspace"
        workspace.mkdir()
        config = root / "mcp.json"
        config.write_text(
            json.dumps({"mcpServers": {"amb": {"type": "http", "url": url}}}), encoding="utf-8"
        )
        allowed = ",".join("mcp__amb__" + t["function"]["name"] for t in session.tools)
        keys = (
            "PATH HOME USERPROFILE SYSTEMROOT TEMP TMP TMPDIR ANTHROPIC_BASE_URL ANTHROPIC_API_KEY"
        )
        env = {k: os.environ[k] for k in keys.split() if k in os.environ}
        env.update(
            CLAUDE_CONFIG_DIR=str(root / "config"),
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
            ENABLE_TOOL_SEARCH="false",
        )
        # Pass the task on stdin. The CLI owns all model turns in this episode.
        result = subprocess.run(
            [
                executable,
                "-p",
                "--bare",
                "--model",
                model,
                "--effort",
                effort,
                "--tools",
                "",
                "--allowedTools",
                allowed,
                "--permission-mode",
                "dontAsk",
                "--strict-mcp-config",
                "--mcp-config",
                str(config),
                "--no-session-persistence",
                "--disable-slash-commands",
                "--system-prompt",
                system["content"] + "\nUse the corresponding mcp__amb__ tools.",
                "--output-format",
                "stream-json",
                "--verbose",
                "--max-turns",
                "16",
            ],
            cwd=workspace,
            env=env,
            input=question["content"],
            capture_output=True,
            encoding="utf-8",
            timeout=timeout,
        )
        summary = {"exit_code": result.returncode}
        for line in result.stdout.splitlines():
            event = json.loads(line)
            if event["type"] == "system" and event.get("subtype") == "init":
                for key in ("claude_code_version", "model", "tools", "mcp_servers"):
                    summary[key] = event.get(key)
            elif event["type"] == "result":
                for key in (
                    "subtype",
                    "is_error",
                    "result",
                    "num_turns",
                    "usage",
                    "modelUsage",
                    "permission_denials",
                ):
                    summary[key] = event.get(key)
        if "subtype" not in summary:
            detail = result.stderr.replace(env["ANTHROPIC_API_KEY"], "[redacted]")
            raise RuntimeError(
                f"Claude Code exited {result.returncode} without a result: {detail[-500:]}"
            )
        if summary["is_error"] or result.returncode:
            detail = summary["result"] or result.stderr or "No error details returned"
            summary["result"] = detail.replace(env["ANTHROPIC_API_KEY"], "[redacted]")
        return summary


def run_db(
    controller: Controller,
    index: int,
    directory: Path,
    *,
    model: str,
    effort: str = "medium",
    executable: str = "claude",
    timeout: float = 600,
) -> Path:
    if not os.environ.get("ANTHROPIC_BASE_URL") or not os.environ.get("ANTHROPIC_API_KEY"):
        raise ValueError("Set ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY for the model gateway")
    task = "dbbench-std"
    if task not in controller.list_workers() or index not in controller.get_indices(task):
        raise ValueError(f"{task}[{index}] unavailable at {controller.base_url}")

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task}-{index}-{time.time_ns()}.json"
    trace = {"task": task, "index": index, "model": model, "effort": effort, "timeout_s": timeout}
    started = time.monotonic()
    try:
        with controller.start_sample(task, index) as session:
            trace.update(
                session_id=session.session_id, initial=session.initial, turns=session.turns
            )
            result = run_claude(
                session, model=model, effort=effort, executable=executable, timeout=timeout
            )
            trace["cli"] = result
            if result["is_error"] or result["exit_code"]:
                raise RuntimeError(
                    f"Claude Code failed (exit={result['exit_code']}, "
                    f"is_error={result['is_error']}): {result['result'][:1000]}"
                )
            if not session.closed:
                raise RuntimeError("Claude Code exited before the worker finished")
            final = session.turns[-1]["response"]
            trace.update(status=final["status"], reward=final["reward"])
            if final["status"] != "completed":
                raise RuntimeError(f"Worker ended with status {final['status']}")
    except Exception as error:
        trace["error"] = str(error)
        raise
    finally:
        trace["elapsed_s"] = round(time.monotonic() - started, 3)
        path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Trace: {path}", flush=True)

    print(f"{task}[{index}] | reward={final['reward']} | actions={len(session.turns)}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model ID served by the gateway")
    parser.add_argument(
        "--effort",
        default="medium",
        help="Claude Code reasoning effort (default: medium). Qwen3.8 accepts low, medium, xhigh.",
    )
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--url", default=DEFAULT_URL, help="AgentRL controller URL")
    parser.add_argument("--output", type=Path, default=Path("outputs/claude"))
    parser.add_argument("--timeout", type=float, default=600, help="CLI time limit in seconds")
    parser.add_argument("--claude", default="claude", help="Claude Code executable")
    args = parser.parse_args()
    run_db(
        Controller(args.url),
        args.index,
        args.output,
        model=args.model,
        effort=args.effort,
        executable=args.claude,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
