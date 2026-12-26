"""Native ALFWorld episode and verification in the existing worker image."""

import hashlib
import json
from pathlib import Path
import sys


def replace_goal(observation, prompt):
    room, marker, goal = observation.partition("Your task is to:")
    if not marker or not goal.strip():
        raise ValueError("Native task header absent")
    room = room.split("\n\n", 1)[-1].strip()
    return "Here is your task. " + room + "\nYour task is to: " + prompt, goal.strip()


class Episode:
    def __init__(self, row):
        sys.path.insert(0, "/app")
        from src.server.tasks.alfworld import ALFWorld
        from src.server.tasks.alfworld.environment import AlfworldEnvWrapper
        from src.server.tasks.alfworld.utils import load_config, process_action, process_ob

        config = load_config("/app/configs/tasks/alfworld.yaml")
        params = config["default"]["parameters"] | config["alfworld-std"]["parameters"]
        self.limit = params["max_step"]
        self.process_action, self.process_ob = process_action, process_ob
        self.available = ALFWorld.get_available_actions
        self.wrapper = AlfworldEnvWrapper(load_config(params["config_path"]))
        game = Path(params["data_path"]) / row["initial"]["game"]
        if hashlib.sha256(game.read_bytes()).hexdigest() != row["initial"]["sha256"]:
            raise ValueError("Unexpected ALFWorld game hash")
        self.env = self.wrapper.create_env(str(game))
        self.outputs = []
        obs, info = self.wrapper.reset_env(self.env)
        self.actions = info["admissible_commands"][0]
        task, self.hidden = replace_goal(obs[0], row["prompt"])
        self.initial = dict(
            messages=[
                dict(role="system", content=ALFWorld.get_task_instruction()),
                dict(role="user", content=task + self.available(self.actions)),
            ],
            tools=params["tools"],
        )

    def interact(self, message):
        call = message["tool_calls"][0]
        output = json.loads(call["function"]["arguments"])["action"]
        self.outputs.append(output)
        action = self.process_action(output, self.actions)
        obs, _, done, info = self.wrapper.step_env(self.env, action)
        self.actions = info["admissible_commands"][0]
        text = self.process_ob(obs[0]).partition("Your task is to:")[0].replace(self.hidden, "")
        status = "running"
        if len(self.outputs) > 3 and len(set(self.outputs[-3:])) == 1:
            status = "task limit reached"
        elif done[0]:
            status = "completed"
        elif len(self.outputs) >= self.limit:
            status = "task limit reached"
        return dict(
            finish=status != "running",
            status=status,
            reward=float(info["won"][0]) if status == "completed" else 0.0,
            messages=[
                dict(role="tool", tool_call_id=call["id"], content=text + self.available(self.actions))
            ],
        )

    def close(self):
        self.wrapper.close_env(self.env)


def open_task(row):
    return Episode(row)


def verify(row):
    reports = {}
    for key, expected in (("actions", 1), ("negative_actions", 0)):
        task = open_task(row)
        try:
            start = task.initial["messages"][-1]["content"]
            if task.hidden in start or start.count(row["prompt"]) != 1:
                raise ValueError("Goal replacement failed")
            if expected:
                first = start
            elif start != first:
                raise ValueError("Reset changed the initial observation")
            trace = row["reference"][key]
            for i, action in enumerate(trace, 1):
                if action not in task.actions:
                    raise ValueError(f"{key} step {i} inadmissible: {action} from {task.actions}")
                call = dict(
                    id=str(i), function=dict(name="take_action", arguments=json.dumps(dict(action=action)))
                )
                result = task.interact({"tool_calls": [call]})
                if result["finish"]:
                    break
            if (
                i != len(trace)
                or result["reward"] != expected
                or (expected and result["status"] != "completed")
            ):
                raise ValueError(f"{key} failed at {i} with {result}")
            reports[key] = dict(steps=i, won=bool(result["reward"]), commands=trace)
        finally:
            task.close()
    return dict(passed=True, budget=task.limit, reset=True, **reports)
