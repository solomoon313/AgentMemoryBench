"""Round-trip Messages requests through a loopback-only scripted upstream."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import httpx

from agentmemorybench.agents.recording import model_requests, record_messages
from agentmemorybench.checkpoints import original_request, worker_turns
from agentmemorybench.tracing.proxy import CATALOG, filter_skill_catalog


def test_catalog_preserves_user_data_and_tool_receipts():
    entries = "- example: Useful.\nFollow this step.\n- update-config: Hidden.\nMore hidden text.\n"
    reminder = CATALOG + "\n" + entries + "</system-reminder>\n"
    raw = dict(type="text", text="Explain update-config.\n" + reminder)
    result = dict(type="tool_result", content=reminder)
    messages = [dict(role="user", content=[dict(type="text", text=reminder), raw, result])]
    req = dict(messages=messages)
    filter_skill_catalog(req, {"example"})
    blocks = messages[0]["content"]
    assert (
        blocks[0]["text"]
        == CATALOG + "\n- example: Useful.\nFollow this step.\n</system-reminder>\n"
    )
    assert blocks[1]["text"] == "Explain update-config.\n" + reminder
    assert blocks[2]["content"] == reminder
    filter_skill_catalog(req, set())
    assert blocks == [raw, result]


def test_recorded_episode():
    skill = dict(type="tool_use", name="Skill", id="one", input={"skill": "review"})
    chunks = [
        dict(
            type="message_start",
            message=dict(role="assistant", content=[], usage={"input_tokens": 12}),
        ),
        dict(type="content_block_start", index=0, content_block={**skill, "input": {}}),
        dict(
            type="content_block_delta",
            index=0,
            delta=dict(type="input_json_delta", partial_json='{"skill":'),
        ),
        dict(
            type="content_block_delta",
            index=0,
            delta=dict(type="input_json_delta", partial_json='"review"}'),
        ),
        dict(type="content_block_stop", index=0),
        dict(type="message_delta", delta=dict(stop_reason="tool_use"), usage=dict(output_tokens=5)),
        dict(type="message_stop"),
    ]
    sse = b"".join(b"data: " + json.dumps(e).encode() + b"\r\n\r\n" for e in chunks)
    seen = []

    class Gateway(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.headers["x-api-key"] == "test-secret"
            # Consume the POST before closing the test connection (Windows can reset it).
            body = self.rfile.read(int(self.headers["content-length"]))
            if self.path.endswith("?limited"):
                self.send_response(429)
                self.send_header("retry-after", "2")
                self.end_headers()
                self.wfile.write(b'{"error":"limited"}')
                return
            seen.append((self.path, json.loads(body)))
            self.send_response(200)
            self.send_header(
                "content-type", "text/event-stream" if len(seen) == 2 else "application/json"
            )
            self.end_headers()
            if len(seen) == 2:
                self.wfile.write(sse)
            else:
                self.wfile.write(b'{"role":"assistant","content":[{"type":"text","text":"done"}]}')

    trace = {}
    first = dict(
        system="system",
        messages=[
            dict(
                role="user",
                content=[
                    dict(type="text", text="Skill: review"),
                    dict(type="text", text="Recalled history\nquestion"),
                ],
            )
        ],
        tools=[dict(name="Skill")],
        model="test",
        stream=True,
    )
    observation = dict(
        role="user",
        content=[
            dict(type="tool_result", tool_use_id="one", content="Launching"),
            dict(type="text", text="Actual instructions"),
        ],
    )
    second = {
        **first,
        "system": "updated",
        "stream": False,
        "messages": [*first["messages"], dict(role="assistant", content=[skill]), observation],
    }
    compact = dict(model="test", messages=[dict(role="user", content="compacted")])
    with HTTPServer(("127.0.0.1", 0), Gateway) as http:
        Thread(target=http.serve_forever, daemon=True).start()
        try:
            with (
                record_messages(f"http://127.0.0.1:{http.server_port}", trace, 5) as url,
                httpx.Client(
                    base_url=url, headers={"x-api-key": "test-secret"}, trust_env=False
                ) as client,
            ):
                client.post("/v1/messages/count_tokens", json={})
                assert client.post("/v1/messages?beta=true", json=first).content == sse
                client.post("/v1/messages", json=second)
                client.post("/v1/messages", json=compact)
                error = client.post("/v1/messages?limited", json=compact)
                assert error.status_code == 429 and error.headers["retry-after"] == "2"
                assert error.json() == {"error": "limited"}
        finally:
            http.shutdown()
    assert seen[1] == ("/v1/messages?beta=true", first)
    assert "test-secret" not in json.dumps(trace)
    assert list(model_requests(trace)) == [first, second, compact, compact]
    assert trace["turns"][-1] == {"http_status": 429}
    assert trace["turns"][0]["usage"] == {"input_tokens": 12, "output_tokens": 5}
    assert trace["turns"][0]["response"]["messages"] == [observation]
    trace["worker"] = dict(request="question", turns=[dict(response=dict(finish=True))])
    assert original_request(trace)["content"] == "question"
    assert len(worker_turns(trace)) == 1
