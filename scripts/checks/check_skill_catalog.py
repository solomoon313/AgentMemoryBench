"""Check the installed CLI with a loopback-only model and synthetic skills."""

import os
import json
import tempfile
import threading
import sys
import re
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from agentmemorybench.agents.claude_code import run_claude
from agentmemorybench.tracing.proxy import CATALOG


def main(exe):
    class Model(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "messages" in r and "count_tokens" not in self.path:
                requests.append(r)
            reply = dict(
                id="msg_demo",
                type="message",
                role="assistant",
                model=r.get("model", "demo"),
                stop_reason="end_turn",
                content=[dict(type="text", text="OK")],
                usage=dict(input_tokens=5, output_tokens=1),
            )
            if "Skill" in [x.get("name") for x in r.get("tools", [])] and len(r["messages"]) == 1:
                reply.update(
                    stop_reason="tool_use",
                    content=[
                        dict(type="tool_use", id="toolu_123", name="Skill", input=dict(skill=want))
                    ],
                )
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    os.environ.update(
        ANTHROPIC_BASE_URL="http://127.0.0.1:" + str(srv.server_port),
        ANTHROPIC_API_KEY="stub",
        PYTHONUTF8="1",
    )
    for names, want in [
        ([], "update-config"),
        (["amb-example", "other-skill"], "amb-example"),
        (["amb-example", "other-skill"], "update-config"),
    ]:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "skills"
            folder.mkdir()
            for name in names:
                f = folder / name
                f.mkdir()
                (f / "SKILL.md").write_text(
                    f"---\nname: {name}\ndescription: Local example\n---\nMARKER-123"
                )
            requests = []
            trace = {}
            result = run_claude(
                None,
                model="Qwen/Qwen3.8-27B",
                question="Hello.",
                effort="medium",
                executable=str(exe),
                timeout=25,
                skills_dir=folder,
                trace=trace,
                native_log=Path(tmp) / "episode.jsonl",
            )
            assert result["exit_code"] == 0 and trace["capture"] == "messages-v1"
            msg = json.dumps(requests[0])
            contents = requests[0]["messages"][0]["content"]
            listed = {
                n
                for b in contents
                if b.get("text", "").startswith(CATALOG)
                for n in re.findall(r"(?m)^- ([\w.:-]+): ", b["text"])
            }
            assert listed == set(names), listed
            assert "update-config" not in str(trace["initial"]["messages"])
            results = [
                b
                for req in requests
                for m in req.get("messages", [])
                if isinstance(m["content"], list)
                for b in m["content"]
                if b["type"] == "tool_result" and b["tool_use_id"] == "toolu_123"
            ]
            assert results and all(bool(b.get("is_error")) == (want not in names) for b in results)
            assert "update-config" not in msg and "claude-api" not in msg and "simplify:" not in msg
            assert all(name in msg for name in names)
            assert ("MARKER-123" in str(requests)) == (want in names)
            assert "Update Config Skill" not in str(requests)
            print("PASS catalog", sorted(listed), want, "loaded" if want in names else "denied")
    srv.shutdown()
    srv.server_close()


if __name__ == "__main__":
    main(sys.argv[1])
