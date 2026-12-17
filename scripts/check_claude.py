"""Check the real CLI and DB worker with a scripted local Messages API. No LLM."""

import argparse
import ast
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

from agentmemorybench.agents.claude_code import run_episode
from agentmemorybench.environments import Controller
from agentmemorybench.environments.controller import DEFAULT_URL
from agentmemorybench.environments.smoke import DB_QUERY


class Gateway(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.startswith("/v1/messages/count_tokens"):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"input_tokens":100}')
            return
        tools = {tool["name"] for tool in body["tools"]}
        assert tools == {"mcp__amb__execute_sql", "mcp__amb__commit_final_answer"}, tools
        assert body["output_config"]["effort"] == "medium", body["output_config"]
        turn = len(body["messages"]) // 2
        usage = {"input_tokens": 100, "output_tokens": 10}
        message = dict(
            id=f"msg_{turn}",
            type="message",
            role="assistant",
            model=body["model"],
            content=[],
            stop_reason=None,
            stop_sequence=None,
            usage=usage,
        )
        if turn == 0:
            name, arguments = "execute_sql", {"query": DB_QUERY}
        else:
            result = body["messages"][-1]["content"][0]["content"]
            text = result if isinstance(result, str) else result[0]["text"]
            if turn == 1:
                rows = ast.literal_eval(text)
                name, arguments = "commit_final_answer", {"answers": [str(r[0]) for r in rows]}
            else:
                assert text == "Episode finished. Stop calling tools.", text
        if turn < 2:
            block = dict(type="tool_use", id=f"tool_{turn}", name="mcp__amb__" + name, input={})
            delta = dict(type="input_json_delta", partial_json=json.dumps(arguments))
            reason = "tool_use"
        else:
            block = dict(type="text", text="")
            delta = dict(type="text_delta", text="Done.")
            reason = "end_turn"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for event in [
            dict(type="message_start", message=message),
            dict(type="content_block_start", index=0, content_block=block),
            dict(type="content_block_delta", index=0, delta=delta),
            dict(type="content_block_stop", index=0),
            dict(
                type="message_delta",
                delta=dict(stop_reason=reason, stop_sequence=None),
                usage=usage,
            ),
            dict(type="message_stop"),
        ]:
            self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--claude", default="claude")
    parser.add_argument("--output", type=Path, default=Path("outputs/check-claude"))
    args = parser.parse_args()
    controller = Controller(args.url)
    with HTTPServer(("127.0.0.1", 0), Gateway) as http:
        os.environ["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{http.server_port}"
        os.environ["ANTHROPIC_API_KEY"] = "local-test-only"
        Thread(target=http.serve_forever, daemon=True).start()
        try:
            path = run_episode(
                controller,
                0,
                args.output,
                model="amb-test",
                executable=args.claude,
                timeout=60,
            )
        finally:
            http.shutdown()
    trace = json.loads(path.read_text(encoding="utf-8"))
    assert trace["reward"] == 1 and len(trace["worker"]["turns"]) == 2, trace["status"]
    assert trace["capture"] == "messages-v1" and len(trace["turns"]) == 3
    assert trace["turns"][-1]["action"]["content"][0]["text"] == "Done."
    assert trace["session_id"] not in controller.list_sessions(), "DB session still active"
    print("PASS Claude Code + MCP + DBBench (scripted gateway)")


if __name__ == "__main__":
    main()
