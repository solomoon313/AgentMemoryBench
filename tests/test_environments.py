"""Exercise real HTTP serialization against a local scripted controller."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from agentmemorybench.environments import Controller
from agentmemorybench.environments.smoke import run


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


def initial(*tools, prompt="question"):
    return (
        200,
        {
            "messages": [{"role": "user", "content": prompt}],
            "tools": [{"type": "function", "function": {"name": name}} for name in tools],
        },
        "37",
    )


def observed(content, turn=1):
    return (
        200,
        {
            "messages": [{"role": "tool", "tool_call_id": f"call_37_{turn}", "content": content}],
            "finish": False,
            "status": "running",
            "reward": 0,
        },
        None,
    )


def completed(reward):
    return (
        200,
        {
            "messages": None,
            "finish": True,
            "status": "completed",
            "reward": reward,
            "metrics": {"score": reward},
        },
        None,
    )


def test_db_round_trip(api, tmp_path):
    controller, requests, replies = api
    replies.extend(
        [
            (200, {"dbbench-std": {}}, None),
            (200, [0, 1], None),
            initial("execute_sql", "commit_final_answer"),
            observed("[('new observation',)]"),
            completed(1),
            (200, {"42": {}}, None),
        ]
    )
    path = run(controller, "dbbench-std", tmp_path)
    assert requests[:3] == [
        ("GET", "/api/list_workers", None, None),
        ("GET", "/api/get_indices?name=dbbench-std", None, None),
        ("POST", "/api/start_sample", None, {"name": "dbbench-std", "index": 0}),
    ]
    trace = json.loads(path.read_text(encoding="utf-8"))
    assert trace["released"] is True
    for i, name in enumerate(["execute_sql", "commit_final_answer"]):
        method, route, sid, body = requests[i + 3]
        assert (method, route, sid) == ("POST", "/api/interact", "37")
        assert body == {"messages": [trace["turns"][i]["action"]]}
        (message,) = body["messages"]
        assert message["role"] == "assistant"
        (call,) = message["tool_calls"]
        assert call["type"] == "function"
        assert call["function"]["name"] == name
        assert call["id"] == f"call_37_{i + 1}"
    assert json.loads(call["function"]["arguments"]) == {"answers": ["new observation"]}
    assert trace["turns"][-1]["response"]["reward"] == 1
    assert requests[-1][1] == "/api/list_sessions"
    assert len(requests) == 6  # no cancel after completion


def test_text_answer_and_string_index(api):
    controller, requests, replies = api
    replies.extend([initial(), completed(0)])
    with controller.start_sample("kg-std", "007") as session:
        result = session.step({"role": "assistant", "content": "Final Answer: #0"})
        assert result.finish and result.messages == [] and result.metrics == {"score": 0}
        with pytest.raises(RuntimeError, match="closed"):
            session.step({})
    assert requests[0][-1]["index"] == "007"
    assert requests[1][-1]["messages"][0]["content"] == "Final Answer: #0"


@pytest.mark.parametrize("failure", ["tool", "http", "caller", "invalid_start"])
def test_cleanup_on_failure(api, failure):
    controller, requests, replies = api
    replies.append(initial("execute_sql") if failure != "invalid_start" else (200, {}, "37"))
    if failure == "http":
        replies.append((500, {"message": "worker disconnected"}, None))
    replies.append((200, None, None))
    expected = {
        "tool": "did not advertise",
        "http": "worker disconnected",
        "caller": "aborted",
        "invalid_start": "initial messages",
    }
    with pytest.raises((RuntimeError, ValueError), match=expected[failure]):
        with controller.start_sample("dbbench-std", 0) as session:
            if failure == "caller":
                raise RuntimeError("aborted")
            session.call_tool("unknown" if failure == "tool" else "execute_sql", query="SELECT 1")
    assert requests[-1] == ("POST", "/api/cancel", "37", {})


@pytest.mark.parametrize(
    ("task", "tool", "prompt", "output"),
    [
        ("webshop-std", "search_action", "shop", "Available Actions: [shoes]"),
        (
            "alfworld-std",
            "take_action",
            "room AVAILABLE ACTIONS: look\\ngo to bed",
            "AVAILABLE ACTIONS: look",
        ),
    ],
)
def test_probes_wait_for_cancel_notice(api, task, tool, prompt, output, tmp_path, monkeypatch):
    controller, requests, replies = api
    monkeypatch.setattr("agentmemorybench.environments.smoke.time.sleep", lambda _: None)
    replies.extend(
        [
            (200, {task: {}}, None),
            (200, [0], None),
            initial(tool, prompt=prompt),
            observed(output),
            (200, None, None),
            (200, {"37": {"cancelling": True}}, None),
            (200, {}, None),
        ]
    )
    run(controller, task, tmp_path)
    assert [r[1] for r in requests[-3:]] == [
        "/api/cancel",
        "/api/list_sessions",
        "/api/list_sessions",
    ]


def test_os_checks_submission_not_correctness(api, tmp_path):
    controller, requests, replies = api
    replies.extend(
        [
            (200, {"os-std": {}}, None),
            (200, [0], None),
            initial("bash_action", "answer_action"),
            observed("The output of the OS:\n\namb-ok\r\n"),
            completed(0),
            (200, {}, None),
        ]
    )
    run(controller, "os-std", tmp_path)
    call = requests[3][-1]["messages"][0]["tool_calls"][0]
    script = json.loads(call["function"]["arguments"])["script"]
    assert script.startswith("sleep ") and "amb-ok" not in script


def test_kg_calls_and_final_answer(api, tmp_path):
    controller, requests, replies = api
    replies.extend(
        [
            (200, {"kg-std": {}}, None),
            (200, [0], None),
            initial("get_relations", "get_neighbors", "intersection"),
            *(observed("Observation", i) for i in range(1, 8)),
            completed(1),
            (200, {}, None),
        ]
    )
    run(controller, "kg-std", tmp_path)
    assert requests[-2][-1]["messages"] == [{"role": "assistant", "content": "Final Answer: #3"}]


def test_wrong_reward_preserves_trace(api, tmp_path):
    controller, _, replies = api
    replies.extend(
        [
            (200, {"dbbench-std": {}}, None),
            (200, [0], None),
            initial("execute_sql", "commit_final_answer"),
            observed("[]"),
            completed(0),
        ]
    )
    with pytest.raises(RuntimeError, match="reward 0"):
        run(controller, "dbbench-std", tmp_path)
    trace = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert trace["turns"][-1]["response"]["reward"] == 0
    assert "reward 0" in trace["error"]


def test_transport_error_keeps_the_attempted_action(api, tmp_path):
    controller, requests, replies = api
    replies.extend(
        [
            (200, {"dbbench-std": {}}, None),
            (200, [0], None),
            initial("execute_sql"),
            (500, {"message": "worker disconnected"}, None),
            (200, None, None),
        ]
    )
    with pytest.raises(RuntimeError, match="worker disconnected"):
        run(controller, "dbbench-std", tmp_path)
    trace = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    assert trace["turns"] == [{"action": requests[3][3]["messages"][0]}]
    assert requests[-1][1] == "/api/cancel"
