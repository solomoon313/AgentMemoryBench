"""Run fixed, model-free checks against deployed AgentMemoryBench workers."""

import argparse
import ast
import json
import time
from pathlib import Path

from .controller import DEFAULT_URL, Controller
from .session import Session, Step

DB_QUERY = "SELECT `Notes` FROM `Jiu-Jitsu Championships Results` WHERE `Method` = 'Decision'"

TASKS = {
    "db": "dbbench-std",
    "os": "os-std",
    "alfworld": "alfworld-std",
    "webshop": "webshop-std",
    "kg": "kg-std",
}


def exercise(session: Session) -> Step | None:
    """Exercise an advertised tool and inspect a task-specific observation."""

    def observe(name: str, **arguments) -> str:
        result = session.call_tool(name, **arguments)
        if result.finish:
            raise RuntimeError(f"{name} ended the sample unexpectedly: {result}")
        call_id = session.turns[-1]["action"]["tool_calls"][0]["id"]
        for message in result.messages:
            if message.get("role") == "tool" and message.get("tool_call_id") == call_id:
                return message["content"]
        raise RuntimeError(f"No matching tool observation for {name}: {result}")

    if session.task == "dbbench-std":
        # Read the answer from the query result, never from the dataset label.
        rows = ast.literal_eval(observe("execute_sql", query=DB_QUERY))
        return session.call_tool("commit_final_answer", answers=[str(row[0]) for row in rows])

    if session.task == "kg-std":
        # Public reference path for kg-std[0]. The worker allocates #0 ... #3.
        observe("get_relations", variable="first dog")
        observe("get_neighbors", variable="first dog", relation="biology.pedigreed_animal.breed")
        observe("get_relations", variable="#0")
        observe("get_neighbors", variable="#0", relation="biology.animal_breed.temperament")
        observe("get_relations", variable="german shepherds")
        observe(
            "get_neighbors",
            variable="german shepherds",
            relation="biology.animal_breed.temperament",
        )
        observe("intersection", variable1="#1", variable2="#2")
        return session.step({"role": "assistant", "content": "Final Answer: #3"})

    if session.task == "os-std":
        # AgentRL drops the first TTY chunk as command echo. Separate the
        # output from that echo and keep the literal marker out of the command.
        output = observe("bash_action", script=r"sleep 0.2 && printf 'amb-%s\n' ok")
        if "amb-ok" not in output:
            raise RuntimeError(output)
        # Exercise native submission. The marker is not a solution to the OS task.
        return session.call_tool("answer_action", answer="amb-ok")

    if session.task == "alfworld-std":
        choices = session.messages[-1]["content"].split("AVAILABLE ACTIONS: ", 1)[1].splitlines()
        output = observe("take_action", action=choices[0])
        if "AVAILABLE ACTIONS:" not in output:
            raise RuntimeError(output)
    elif session.task == "webshop-std":
        output = observe("search_action", keywords="shoes")
        if "Available Actions:" not in output:
            raise RuntimeError(output)
    else:
        raise ValueError(session.task)

    # These two probes intentionally stop after one transition to exercise /cancel.
    return None


def run(controller: Controller, task: str, directory: Path) -> Path:
    if task not in controller.list_workers():
        raise RuntimeError(f"{task} is not registered at {controller.base_url}")
    indices = controller.get_indices(task)
    index = next((i for i in indices if str(i) == "0"), None)
    if index is None:
        raise RuntimeError(f"{task} does not advertise the expected sample 0")

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{task}-{time.time_ns()}.json"
    trace = {"task": task, "index": index}
    try:
        with controller.start_sample(task, index) as session:
            trace.update(
                session_id=session.session_id, initial=session.initial, turns=session.turns
            )
            result = exercise(session)
            if result is not None:
                if not result.finish or result.status != "completed":
                    raise RuntimeError(f"Unexpected terminal response: {result}")
                if task in {"dbbench-std", "kg-std"} and result.reward != 1:
                    raise RuntimeError(f"Reference action failed with reward {result.reward}")
            trace["outcome"] = result.status if result else "observation_only"

        # Cancellation can remain visible until the worker acknowledges cleanup.
        deadline = time.monotonic() + 30
        while session.session_id in controller.list_sessions():
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Session {session.session_id} was not released")
            time.sleep(0.5)
        trace["released"] = True
    except Exception as error:
        trace["error"] = str(error)
        raise
    finally:
        path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
    outcome = f"{result.status}, reward={result.reward}" if result else "observed and cancelled"
    print(f"PASS {task}[{index}] | {outcome} | session released | {path}", flush=True)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", choices=[*TASKS, "all"], default="db", nargs="?")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output", type=Path, default=Path("outputs/smoke"))
    args = parser.parse_args()
    controller = Controller(args.url)
    tasks = TASKS.values() if args.worker == "all" else [TASKS[args.worker]]
    for task in tasks:
        print(f"Checking {task} at {args.url}", flush=True)
        run(controller, task, args.output)


if __name__ == "__main__":
    main()
