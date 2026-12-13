"""Exercise real HTTP serialization against a local scripted controller."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from agentmemorybench.environments import Controller


@pytest.fixture
def api():
    requests = []
    replies = []

    class Handler(BaseHTTPRequestHandler):
        def handle_request(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            requests.append(
                (
                    self.command,
                    self.path,
                    self.headers.get("session_id"),
                    json.loads(body) if body else None,
                )
            )
            code, data, sid = replies.pop(0)
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            if sid:
                self.send_header("session_id", sid)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        do_GET = do_POST = handle_request

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield (
                Controller(f"http://127.0.0.1:{server.server_port}/api/", timeout=3),
                requests,
                replies,
            )
        finally:
            server.shutdown()
            thread.join()
    assert not replies, "expected more controller requests"
