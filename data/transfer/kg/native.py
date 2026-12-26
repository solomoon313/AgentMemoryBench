"""Transfer bridge for the original kg-std image, /app on PYTHONPATH."""

import json
import logging
import os
from queue import Queue
import sys
from threading import Thread
from types import SimpleNamespace

URL = os.getenv("AMB_FREEBASE_URL", "http://freebase:3001/sparql")


class Session:
    """Relay the synchronous native worker one assistant turn at a time."""

    def __init__(self, row):
        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        from src.server.tasks.knowledgegraph import task
        from src.server.tasks.knowledgegraph import api

        for cache in (
            api.variable_relations_cache,
            api.variable_attributes_cache,
            api.relation_cache,
            api.attribute_cache,
        ):
            cache.clear()
        self.id = int(row["target_id"].split("-")[-1])
        self.actions, self.responses = Queue(), Queue()
        self.messages = []
        self.reward = 0
        env = SimpleNamespace(
            sync_start_session=lambda key: (self.id, None, {key: URL}),
            sync_end_session=lambda session_id: None,
        )
        self.task = SimpleNamespace(
            logger=logging.getLogger("kg"),
            env_controller=env,
            inputs=[
                dict(
                    question=row["prompt"].rsplit("\nEntities: [", 1)[0], entities=row["initial"]["entities"]
                )
            ],
            targets=[set(row["reference"]["answer_argument"])],
            max_rounds=15,
            one_shot=True,
            MAX_TIMEOUTS_PER_SAMPLE=task.KnowledgeGraph.MAX_TIMEOUTS_PER_SAMPLE,
            _calculate_f1=task.KnowledgeGraph._calculate_f1,
        )
        self.module = task
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()
        self.initial = {"messages": self.receive()["messages"], "tools": task.TOOLS}

    def inject(self, item):
        if isinstance(item, self.module.RewardHistoryItem):
            self.reward = float(item.reward)
        elif isinstance(item, list):
            self.messages.extend(item)
        else:
            self.messages.append(item)

    def sync_action(self):
        self.responses.put(dict(finish=False, status="running", reward=0.0, messages=self.messages))
        self.messages = []
        action = self.actions.get()
        if action is None:
            raise GeneratorExit
        return SimpleNamespace(messages=[action])

    def run(self):
        try:
            result = self.module.KnowledgeGraph.sync_start_sample(self.task, 0, self)
            if result.status == self.module.SampleStatus.TASK_ERROR:
                raise RuntimeError("KG worker error")
            status = (
                "task limit reached"
                if result.status == self.module.SampleStatus.TASK_LIMIT_REACHED
                else "completed"
            )
            self.responses.put(dict(finish=True, status=status, reward=self.reward, messages=self.messages))
        except GeneratorExit:
            return
        except BaseException as error:
            self.responses.put(error)

    def receive(self):
        reply = self.responses.get()
        if isinstance(reply, BaseException):
            raise RuntimeError("KG session failed") from reply
        return reply

    def interact(self, message):
        self.actions.put(message)
        return self.receive()

    def close(self):
        self.actions.put(None)
        self.worker.join()


def open_task(row):
    return Session(row)


def parse(action):
    op, args = action[:-1].split("(")
    return op, args.split(",")


def tree(actions):
    nodes = []
    for action in actions:
        op, args = parse(action)
        if op in ("get_attributes", "get_relations"):
            continue
        nodes.append((op, *(nodes[int(arg[1:])] if arg.startswith("#") else arg for arg in args)))
    return nodes


def independent_query(node, limit):
    """Forward triples directly from the action tree, retaining ties."""
    clauses = []
    seeds = set()

    def expand(branch, out):
        op, left, *right = branch
        if op == "intersection":
            expand(left, out)
            expand(right[0], out)
        elif op == "get_neighbors":
            if isinstance(left, str):
                seeds.add(left)
                start = "ns:" + left
            else:
                start = "?v" + str(len(clauses))
            clauses.append(f"{start} ns:{right[0]} {out} .")
            if not isinstance(left, str):
                expand(left, start)
        else:
            expand(left, out)

    expand(node, "?x")
    where = " ".join(clauses + [f"FILTER(?x != ns:{mid})" for mid in sorted(seeds)])
    result = "DISTINCT ?x"
    if node[0] == "count":
        result = "(COUNT(DISTINCT ?x) AS ?n)"
    elif node[0].startswith("arg"):
        func = node[0][3:].upper()
        where += f" ?x ns:{node[2]} ?value ."
        where += f" {{SELECT ({func}(?value) AS ?extreme) WHERE {{ {where} }} }} FILTER(?value = ?extreme)"
    return f"PREFIX ns: <http://rdf.freebase.com/ns/> SELECT {result} WHERE {{ {where} }} LIMIT {limit}"


def ablations(node):
    if node[0] == "intersection":
        yield node[1]
        yield node[2]
    for j, child in enumerate(node):
        if isinstance(child, tuple):
            for replacement in ablations(child):
                yield (*node[:j], replacement, *node[j + 1 :])


def verify(row):
    ref = row["reference"]
    first = open_task(row)
    initial = first.initial
    first.close()
    session = open_task(row)
    try:
        if session.initial != initial or initial["messages"][-1]["content"] != row["prompt"]:
            return dict(passed=False, error="reset mismatch")
        for j, action in enumerate(ref["actions"]):
            name, args = parse(action)
            payload = dict(zip(session.module.TOOLS_PARAM_ORDER[name], args))
            reply = session.interact(
                dict(
                    role="assistant",
                    tool_calls=[
                        dict(
                            id=f"call_{j}",
                            type="function",
                            function=dict(name=name, arguments=json.dumps(payload)),
                        )
                    ],
                )
            )
            if reply["finish"] or not reply["messages"][-1]["content"].startswith(
                ("Observation: [", "Observation: variable #")
            ):
                return dict(passed=False, action=action, reply=reply)
        nodes = tree(ref["actions"])
        final = session.interact(dict(role="assistant", content=f"Final Answer: #{len(nodes) - 1}"))
        if final["reward"] != 1:
            return dict(passed=False, error="native reference", reply=final)
    finally:
        session.close()
    executor = session.module.SparqlExecuter(URL)
    gold = set(ref["answer_argument"])

    def execute(branch):
        return set(executor.execute_query(independent_query(branch, len(gold) + 1)))

    if execute(nodes[-1]) != gold:
        return dict(passed=False, error="independent SPARQL")
    variants = dict.fromkeys([*nodes[:-1], *ablations(nodes[-1])])
    if ref.get("alternative"):
        other = ref["alternative"]
        alternative = tree(other["actions"])[-1]
        actual = set(
            executor.execute_query(independent_query(alternative, len(other["answer_argument"]) + 1))
        )
        if actual != set(other["answer_argument"]) or actual == gold:
            return dict(passed=False, error="alternative branch")
    collisions = [str(v) for v in variants if execute(v) == gold]
    return dict(passed=not collisions, reward=final["reward"], ablations=len(variants), collisions=collisions)
