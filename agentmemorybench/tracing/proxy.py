"""Per-episode loopback relay for the Anthropic Messages API."""

import json
import re
import secrets
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import httpx

from .messages import decode_message, model_trace


CATALOG = "<system-reminder>\nThe following skills are available for use with the Skill tool:\n"


def filter_skill_catalog(request, published):
    """Rewrite only Claude Code 2.1.143's skill reminders, including repeated history."""
    for message in request.get("messages", []):
        content = message["content"]
        if message["role"] != "user" or not isinstance(content, list):
            continue
        for block in content.copy():
            if block.get("type") != "text" or not block["text"].startswith(CATALOG):
                continue
            body, closing, tail = block["text"][len(CATALOG) :].partition("</system-reminder>")
            entries = re.split(r"(?m)(?=^- [\w.:-]+: )", body)
            kept = [
                entry
                for entry in entries
                if entry.startswith("- ") and entry[2:].partition(": ")[0] in published
            ]
            if kept:
                block["text"] = CATALOG + "\n" + "".join(kept) + closing + tail
            elif tail.strip():
                block["text"] = tail
            else:
                content.remove(block)


@contextmanager
def record_messages(upstream, trace, timeout, *, published=None):
    """Only the isolated CLI gets the relay URL. Never persist HTTP headers."""
    upstream = upstream.rstrip("/")
    prefix = "/" + secrets.token_hex(20)
    calls = []

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            path = self.path.removeprefix(prefix)
            route = path.partition("?")[0]
            if path == self.path or route not in ("/v1/messages", "/v1/messages/count_tokens"):
                self.send_error(404)
                return
            body = self.rfile.read(int(self.headers["Content-Length"]))
            headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in {"host", "content-length", "connection", "accept-encoding"}
            }
            turn = {}
            request = json.loads(body)
            if published is not None:
                filter_skill_catalog(request, published)
                body = json.dumps(request, ensure_ascii=False).encode()
            if route == "/v1/messages":
                calls.append((request, turn))
            try:
                with client.stream("POST", upstream + path, content=body, headers=headers) as reply:
                    turn["http_status"] = reply.status_code
                    self.send_response(reply.status_code)
                    for name in ("content-type", "retry-after", "request-id"):
                        if name in reply.headers:
                            self.send_header(name, reply.headers[name])
                    self.end_headers()
                    data = bytearray()
                    for chunk in reply.iter_bytes():
                        self.wfile.write(chunk)
                        data.extend(chunk)
                    if reply.is_success and route == "/v1/messages":
                        message = decode_message(
                            bytes(data),
                            "text/event-stream" in reply.headers.get("content-type", ""),
                        )
                        turn.update(
                            action=dict(role=message["role"], content=message["content"]),
                            stop_reason=message.get("stop_reason"),
                            usage=message.get("usage"),
                        )
            except (httpx.HTTPError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                turn["capture_error"] = type(exc).__name__
                if "http_status" not in turn:
                    self.send_error(502)

    with (
        httpx.Client(timeout=timeout, trust_env=False) as client,
        ThreadingHTTPServer(("127.0.0.1", 0), Relay) as server,
    ):
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}{prefix}"
        finally:
            server.shutdown()
            thread.join()
            if calls:
                trace["initial"], trace["turns"] = model_trace(calls)
                trace["capture"] = "messages-v1"
            else:
                trace["capture"] = "cli-only"
