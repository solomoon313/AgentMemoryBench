"""Per-episode loopback relay for the Anthropic Messages API."""

import json
import secrets
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import httpx


def decode_message(data: bytes, streaming: bool) -> dict:
    """Assemble text and tool calls from Messages SSE, preserving partial JSON fragments."""
    if not streaming:
        return json.loads(data)
    message = {}
    arguments = {}
    for line in data.split(b"\n"):
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            continue
        event = json.loads(payload)
        kind = event["type"]
        if kind == "message_start":
            message = event["message"]
        elif kind == "content_block_start":
            message["content"].append(event["content_block"])
        elif kind == "content_block_delta":
            i, delta = event["index"], event["delta"]
            block = message["content"][i]
            if "partial_json" in delta:
                arguments.setdefault(i, []).append(delta["partial_json"])
            for key in ("text", "thinking", "signature"):
                if key in delta:
                    block[key] = block.get(key, "") + delta[key]
        elif kind == "message_delta":
            message.update(event["delta"])
            message.setdefault("usage", {}).update(event.get("usage", {}))
        elif kind == "error":
            raise ValueError("Messages streaming error")
        elif kind == "message_stop":
            for i, parts in arguments.items():
                raw = "".join(parts)
                if raw:
                    message["content"][i]["input"] = json.loads(raw)
            return message
    raise ValueError("Incomplete Messages stream")


def model_trace(calls):
    """Store the first request once. Each response contains the next input delta."""
    turns = []
    previous = []
    options = {}
    for request, turn in calls:
        messages = request.pop("messages")
        request.pop("metadata", None)  # CLI user and session identifiers
        for message in messages:
            if isinstance(message["content"], list):
                for block in message["content"]:
                    block.pop("cache_control", None)
        if not turns:
            initial = {**request, "messages": messages}
        else:
            # CLI may compact or rewrite history. Never guess which text survived.
            start = len(previous)
            if messages[:start] != previous:
                start = 0
            delta = dict(messages=messages[start:])
            if not start:
                delta["replace_history"] = True
            if request != options:
                delta["changed"] = {
                    k: v for k, v in request.items() if k not in options or options[k] != v
                }
                if removed := sorted(options.keys() - request.keys()):
                    delta["removed"] = removed
            turns[-1]["response"] = delta
        options = request
        previous = messages + [turn["action"]] if "action" in turn else messages
        turns.append(turn)
    return initial, turns


def model_requests(trace):
    """Yield each model input reconstructed from the recorded history deltas."""
    if trace.get("capture") != "messages-v1":
        raise ValueError("This trace has no Messages API capture")
    request = trace["initial"]
    for turn in trace["turns"]:
        yield request
        if "response" not in turn:
            break
        delta = turn["response"]
        history = [] if delta.get("replace_history") else request["messages"]
        if not delta.get("replace_history") and "action" in turn:
            history = [*history, turn["action"]]
        request = {
            **request,
            **delta.get("changed", {}),
            "messages": [*history, *delta["messages"]],
        }
        for key in delta.get("removed", []):
            del request[key]


@contextmanager
def record_messages(upstream, trace, timeout):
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
            if route == "/v1/messages":
                calls.append((json.loads(body), turn))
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
