"""Single serial WebShop worker. Imports the original image only on first use."""

import json
import random
import re
from copy import copy
from functools import lru_cache
import sys

SYSTEM = """You are web shopping.
I will give you instructions about what to do.
You have to follow the instructions.
Every round I will give you an observation and a list of available actions,
you have to respond with calling a tool provided based on the state and instruction.
You can use search tool if search is available.
You can click one of the buttons in clickables.
If the action is not valid, perform nothing.
Keywords in search are up to you, but the value in click must be a value in the list of available actions.
Remember that your keywords in search should be carefully designed.
Your should first think about what to do, then call a tool correspondingly.
You should always use a tool, even if you have questions to confirm. You can use whatever tool is available and do not need permission from the user.
"""
TOOLS = [
    dict(
        type="function",
        function=dict(
            name=fn,
            description=desc,
            parameters=dict(
                type="object",
                properties={arg: dict(type="string", description=help_text)},
                required=[arg],
                additionalProperties=False,
            ),
        ),
    )
    for fn, arg, desc, help_text in [
        (
            "search_action",
            "keywords",
            "Use search functionality with specified keywords.",
            "The keywords to use in the search function.",
        ),
        (
            "click_action",
            "value",
            "Click a button or link with a specified value.",
            "The value to click from the list of available actions.",
        ),
    ]
]


def price(seed, asin, pricing):
    if not pricing:
        return 100.0
    if len(pricing) == 1:
        return pricing[0]
    return random.Random(f"webshop/price/{seed}/{asin}").uniform(*pricing[:2])


def budget(seed, target, amount):
    choices = [10.0 * i for i in range(1, 100) if i * 10 > amount][:4]
    return (
        max(random.Random(f"webshop/budget/{seed}/{target}").sample(choices, 2))
        if len(choices) > 1
        else 1000000
    )


@lru_cache(None)
def catalog():
    sys.path.insert(0, "/usr/src/webshop")
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv

    env = WebAgentTextEnv(observation_mode="text", human_goals=True)
    server = env.server
    server.user_sessions.clear()
    server.ranged = [
        (a, p) for a, p in server.product_item_dict.items() if len(p["pricing"]) > 1
    ]
    return server, WebAgentTextEnv


@lru_cache(3)
def prices(seed):
    server, _ = catalog()
    return {a: price(seed, a, p["pricing"]) for a, p in server.ranged}


class Episode:
    def __init__(self, row):
        base, Env = catalog()
        # The worker runs one episode at a time. Both templates read the same item objects.
        if getattr(base, "display_seed", None) != row["seed"]:
            sampled = prices(row["seed"])
            base.product_prices.update(sampled)
            for asin, item in base.ranged:
                item["Price"] = f"${sampled[asin]:.2f}"
            base.display_seed = row["seed"]
        server = copy(base)
        server.user_sessions = {}
        server.assigned_instruction_text = None
        r = row["reference"]
        a = r["asin"]
        init = row["initial"]
        assert server.product_prices[a] == init["price"]
        assert budget(row["seed"], row["target_id"], init["price"]) == init["budget"]
        p = server.product_item_dict[a]
        self.goal = {
            k: p[k] for k in ("asin", "category", "query", "name", "product_category")
        }
        self.goal.update(
            instruction_text=row["prompt"],
            attributes=r["attributes"],
            price_upper=init["budget"],
            goal_options=list(r["options"].values()),
            weight=1,
        )
        server.goals = [self.goal]
        server.weights = [1]
        server.cum_weights = [0, 1]
        self.env = Env(observation_mode="text", server=server, human_goals=True)
        assert row["prompt"] in self.env.observation
        self.turns = 0
        self.initial = dict(
            messages=[
                dict(role="system", content=SYSTEM),
                dict(
                    role="user",
                    content=f"The initial observation:\n{self.env.observation}\n\nAvailable Actions:\n{self.env.get_available_actions()}",
                ),
            ],
            tools=TOOLS,
        )

    def interact(self, message):
        call = message["tool_calls"][0]
        fn = call["function"]
        args = json.loads(fn["arguments"])
        action = (
            f"search[{args['keywords']}]"
            if fn["name"] == "search_action"
            else f"click[{args['value']}]"
        )
        obs, reward, done, _ = self.env.step(action)
        self.turns += 1
        status = (
            "completed"
            if done
            else ("task limit reached" if self.turns >= 20 else "running")
        )
        content = f"Action: {action}\n\nObservation:\n{obs}\n\nAvailable Actions:\n{self.env.get_available_actions()}"
        return dict(
            finish=status != "running",
            status=status,
            reward=float(reward),
            messages=[dict(role="tool", tool_call_id=call["id"], content=content)],
        )

    def close(self):
        self.env.server.user_sessions.clear()
        self.env.close()


def open_task(row):
    return Episode(row)


def verify(row):
    episode = open_task(row)
    from web_agent_site.engine.goal import get_reward, get_option_reward

    env = episode.env
    r = row["reference"]
    a = r["asin"]
    p = env.server.product_item_dict[a]
    goal = episode.goal
    opts = r["options"]
    initial = episode.initial
    # Use accessible text-based searches only. Each attempt starts at the home page.
    queries = [
        r["search"],
        " ".join(re.findall(r"\w+", p["Title"])[:14]),
        " ".join(re.findall(r"\w+", p["Title"])),
    ]
    trace = []
    for query in dict.fromkeys(queries):
        env.reset(session=0)
        assert (
            row["prompt"] in env.observation
            and env.server.user_sessions[env.session]["goal"] == goal
        )
        trace = ["search[" + query + "]"]
        env.step(trace[0])
        for _ in range(5):
            buttons = env.get_available_actions()["clickables"]
            if a.lower() in buttons or "next >" not in buttons:
                break
            trace.append("click[next >]")
            env.step(trace[-1])
        if a.lower() in buttons:
            break
    if a.lower() not in buttons:
        episode.close()
        return dict(passed=False, reason="unreachable", queries=queries)
    assert p["Price"] in env.observation
    for value in [a.lower(), *opts.values(), "buy now"]:
        assert value in env.get_available_actions()["clickables"], value
        trace.append("click[" + value + "]")
        _, reward, done, _ = env.step(trace[-1])
        if value == a.lower():
            assert p["Price"] in env.observation
    session = env.server.user_sessions[env.session]
    assert session["options"] == opts

    def score(asin, options):
        return get_reward(
            env.server.product_item_dict[asin],
            goal,
            env.server.product_prices[asin],
            options,
        )

    old = score(r["old_asin"], r["old_options"])
    replay = score(a, r["old_options"])
    omissions = []
    wrong = []
    wrong_example = None
    for k, v in opts.items():
        omissions.append(score(a, {j: x for j, x in opts.items() if j != k}))
        for x in p["options"][k]:
            if x != v:
                altered = dict(opts)
                altered[k] = x
                wrong.append(
                    get_option_reward(list(altered.values()), goal["goal_options"])[0]
                )
                if wrong_example is None:
                    wrong_example = dict(
                        options=altered, reward=float(score(a, altered))
                    )
    episode.close()
    fresh = open_task(row)
    reset = (
        fresh.initial == initial
        and not fresh.env.server.user_sessions[fresh.env.session]["options"]
    )
    fresh.close()
    passed = (
        done
        and reward == 1
        and len(trace) <= 20
        and reset
        and max([old, replay, *omissions, *wrong]) < 1
        and (wrong_example is None or wrong_example["reward"] < 1)
    )
    return dict(
        passed=bool(passed),
        trace=trace,
        reward=float(reward),
        old=float(old),
        replay=float(replay),
        omissions=omissions,
        wrong_count=len(wrong),
        wrong_example=wrong_example,
        max_wrong_option_score=max(wrong, default=None),
        reset=reset,
    )
