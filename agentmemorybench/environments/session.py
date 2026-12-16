"""One sample. The controller receives only the current assistant turn."""

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

GRADED_STATUSES = {
    "completed",
    "task limit reached",
    "agent invalid action",
    "agent validation failed",
}

if TYPE_CHECKING:
    from .controller import Controller


def tool_observations(turn: dict) -> list[dict]:
    """Return only the current call's messages that MCP exposes to the agent."""
    if turn["response"]["finish"]:
        return []
    call_id = turn["action"]["tool_calls"][0]["id"]
    return [
        m
        for m in turn["response"]["messages"]
        if m["role"] == "tool" and m.get("tool_call_id") == call_id
    ]


@dataclass(frozen=True)
class Step:
    messages: list[dict]
    finish: bool
    status: str
    reward: float
    metrics: dict


@dataclass
class Session:
    controller: "Controller"
    session_id: str
    task: str
    index: int | str
    initial: dict = field(default_factory=dict, init=False)
    turns: list[dict] = field(default_factory=list, init=False)
    closed: bool = field(default=False, init=False)

    @property
    def messages(self) -> list[dict]:
        """Initial prompt, including any in-context examples from the worker."""
        return self.initial["messages"]

    @property
    def tools(self) -> list[dict]:
        return self.initial.get("tools") or []

    def call_tool(self, name: str, **arguments) -> Step:
        if name not in {tool["function"]["name"] for tool in self.tools}:
            raise ValueError(f"{self.task} did not advertise tool {name!r}")
        call = {
            "id": f"call_{self.session_id}_{len(self.turns) + 1}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }
        return self.step({"role": "assistant", "tool_calls": [call]})

    def step(self, message: dict) -> Step:
        """Send one assistant message, including a plain-text final answer if required."""
        if self.closed:
            raise RuntimeError("Episode closed. Stop calling tools.")
        turn = {"action": message}
        self.turns.append(turn)
        result = self.controller.interact(self.session_id, message)
        turn["response"] = result
        if not isinstance(result.get("finish"), bool):
            raise ValueError("Expected a boolean finish flag from /interact")
        self.closed = result["finish"]
        return Step(
            messages=result.get("messages") or [],
            finish=self.closed,
            status=result["status"],
            reward=result["reward"],
            metrics=result.get("metrics") or {},
        )
