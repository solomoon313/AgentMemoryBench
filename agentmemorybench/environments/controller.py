"""Synchronous HTTP client for the AgentRL controller."""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPResponse
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .session import Session

DEFAULT_URL = "http://127.0.0.1:5038/api"


class Controller:
    def __init__(self, base_url: str = DEFAULT_URL, *, timeout: float = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, path: str, body: dict | None = None, sid: str | None = None) -> HTTPResponse:
        request = Request(self.base_url + path)
        if body is not None:
            request.data = json.dumps(body).encode()
            request.add_header("Content-Type", "application/json")
        if sid is not None:
            request.add_header("session_id", sid)
        try:
            return urlopen(request, timeout=self.timeout)
        except HTTPError as exc:
            detail = exc.read(1024).decode(errors="replace")
            raise RuntimeError(f"{path} returned HTTP {exc.code}: {detail}") from exc

    def list_workers(self) -> dict:
        with self._request("/list_workers") as response:
            return json.load(response)

    def list_sessions(self) -> dict:
        with self._request("/list_sessions") as response:
            return json.load(response)

    def get_indices(self, task: str) -> list[int | str]:
        with self._request("/get_indices?" + urlencode({"name": task})) as response:
            indices = json.load(response)
        if not isinstance(indices, list) or any(type(i) not in (int, str) for i in indices):
            raise ValueError(f"Invalid indices for {task}")
        return indices

    @contextmanager
    def start_sample(self, task: str, index: int | str) -> Iterator[Session]:
        """Own one sample until completion or cancellation. Never cancel other sessions."""
        with self._request("/start_sample", {"name": task, "index": index}) as response:
            sid = response.headers.get("session_id")
            if not sid:
                raise ValueError("/start_sample did not return a session_id header")
            session = Session(self, sid, task, index)
            failure = None
            try:
                session.initial = json.load(response)
                messages = session.initial.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise ValueError(
                        f"Missing initial messages for {task}[{index}] (session {sid}). "
                        "Check the worker initialization logs."
                    )
                yield session
            except BaseException as exc:
                failure = exc
                raise
            finally:
                if not session.closed:
                    try:
                        self.cancel(sid)
                    except (RuntimeError, OSError) as cleanup:
                        if failure is None:
                            raise
                        # Avoid basicConfig binding a process-wide handler to this run's stderr.
                        logging.getLogger(__name__).warning(
                            "Cleanup of session %s also failed: %s", sid, cleanup
                        )
                    session.closed = True

    def interact(self, sid: str, message: dict) -> dict:
        with self._request("/interact", {"messages": [message]}, sid) as response:
            return json.load(response)

    def cancel(self, sid: str) -> None:
        with self._request("/cancel", {}, sid):
            pass
