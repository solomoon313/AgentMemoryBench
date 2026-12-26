import unittest
from judge_v8.judge import Judge, compact


def make_item():
    def side(s, score):
        return dict(
            reward=score,
            gaps=[],
            events=[
                dict(
                    id=s + "1",
                    step=1,
                    kind="memory",
                    text="shared",
                    visible_steps=[1, 2],
                ),
                dict(
                    id=s + "2",
                    step=1,
                    kind="memory",
                    text="key X" + s,
                    visible_steps=[1],
                ),
                dict(
                    id=s + "3",
                    step=1,
                    kind="action",
                    text="choose " + s,
                    visible_steps=[],
                ),
                dict(
                    id=s + "4",
                    step=1,
                    kind="observation",
                    text="done",
                    visible_steps=[],
                ),
                dict(id=s + "5", step=2, kind="answer", text="result", visible_steps=[]),
            ],
        )

    return dict(
        id="trial",
        meta=dict(method="mem0", target="test", kind="execution", direction="gain"),
        case=dict(task="Choose", A=side("A", 0), B=side("B", 1)),
    )


LOCK = dict(a="A3", b="B3", reason="action differs")
MEM = dict(side="both")
COMMIT = dict(
    outcome_a_id="A4",
    outcome_b_id="B4",
    reason="key",
    alternative="chance",
    label="related",
)


class TestJudge(unittest.TestCase):
    def setUp(self):
        self.j = Judge(make_item())

    def test_blind(self):
        j = self.j
        self.assertNotIn("key X", j.user)
        self.assertNotIn("scores", j.user)
        with self.assertRaises(ValueError):
            j.call("get_injected_memory", MEM)
        with self.assertRaises(ValueError):
            j.call("lock_decision", dict(LOCK, a="B3"))
        self.assertIn("scores", j.call("lock_decision", LOCK))
        with self.assertRaises(ValueError):
            j.call("lock_decision", LOCK)

    def test_ranges(self):
        j = self.j
        j.call("lock_decision", LOCK)
        with self.assertRaises(ValueError):
            j.call("get_injected_memory", dict(MEM, cursor=1))
        r = j.call("get_injected_memory", dict(MEM, start=2, end=2))
        self.assertEqual([e["id"] for e in r["rows"]], ["A2", "B2"])
        self.assertEqual(r["unread"], 2)
        self.assertEqual(j.call("get_injected_memory", dict(side="A", start=1, end=1))["unread"], 1)
        j.call("get_trajectory", dict(MEM, start=1, end=1))
        with self.assertRaisesRegex(ValueError, "all memory"):
            j.call("commit_attribution", dict(COMMIT, label="unrelated"))
        j.call("get_injected_memory", MEM)
        j.call("commit_attribution", dict(COMMIT, label="unrelated"))
        self.assertEqual(j.verdict["citations"], {"A": ["A3", "A4"], "B": ["B3", "B4"]})

    def test_visibility(self):
        j = self.j
        j.call("lock_decision", dict(LOCK, a="A5"))
        j.call("get_injected_memory", MEM)
        with self.assertRaisesRegex(ValueError, "Not visible"):
            j.call(
                "commit_attribution",
                dict(
                    COMMIT,
                    outcome_a_id="A5",
                    outcome_b_id="B5",
                    memory_id="A2",
                    quote="key",
                ),
            )

    def test_prose(self):
        j = self.j
        j.call("lock_decision", LOCK)
        j.call("get_injected_memory", MEM)
        j.call("get_trajectory", dict(MEM, start=1, end=1))
        with self.assertRaisesRegex(ValueError, "outcome_a_id.*A4"):
            j.call("commit_attribution", dict(COMMIT, outcome_a_id="A4: search ended"))
        j.call(
            "commit_attribution",
            dict(label="insufficient", reason="unclear", alternative="guess"),
        )
        self.assertEqual(j.verdict["citations"], {})

    def test_qa(self):
        item = make_item()
        item["meta"]["kind"] = "qa"
        for s in "AB":
            item["case"][s]["events"][1]["visible_steps"] = [2]
        for label in ["insufficient", "related"]:
            j = Judge(item)
            self.assertNotIn("outcome_a_id", j.tools[-1]["inputSchema"]["properties"])
            j.call("lock_decision", dict(LOCK, a="A5", b="B5"))
            j.call("get_injected_memory", MEM)
            args = dict(label=label, reason="answer", alternative="chance")
            if label == "related":
                args.update(memory_id="A2", quote="key")
            else:
                args.update(scoring_review=True)
            j.call("commit_attribution", args)
            self.assertEqual(j.verdict["scoring_review"], label == "insufficient")
            if label == "related":
                self.assertEqual(j.verdict["citations"]["A"], ["A5", "A5"])
                self.assertEqual(j.verdict["effect"], "help" if j.mapping["A"] == "B" else "harm")

    def test_long(self):
        item = make_item()
        item["case"]["A"]["events"][0]["text"] = "x" * 20000
        j = Judge(item)
        j.call("lock_decision", LOCK)
        r = j.call("get_injected_memory", MEM)
        self.assertEqual(max(len(x["text"]) for x in r["rows"]), 20000)
        self.assertEqual(r["unread"], 0)
        self.assertEqual(compact([1, 2, 4]), "1-2,4")


class WebShopTests(unittest.TestCase):
    def test_budget_check_and_mapping(self):
        for key in ["c1f12d533bcaa910", "fb793d377fbb72ea"]:
            item = make_item()
            item["id"] = key
            item["meta"].update(target="webshop-std/111", task_mismatch=True)
            for s, price in zip("AB", [90, 70]):
                item["case"][s]["events"].insert(
                    0,
                    dict(
                        id=s + "0",
                        kind="observation",
                        step=0,
                        text=f"price lower than {price}.00 dollars",
                    ),
                )
            j = Judge(item)
            self.assertIn("price_check", j.tools[-1]["inputSchema"]["required"])
            self.assertEqual(j.budgets["A"], "90.00" if j.mapping["A"] == "A" else "70.00")
            j.call("lock_decision", dict(a="A4", b="B4", reason="choice"))
            j.call("get_injected_memory", MEM)
            with self.assertRaisesRegex(ValueError, "price_check"):
                j.call("commit_attribution", COMMIT)
            for risk in ["possible", "supported"]:
                for label in ["related", "unrelated"]:
                    with self.assertRaisesRegex(ValueError, "insufficient"):
                        j.call(
                            "commit_attribution",
                            dict(COMMIT, label=label, price_check=risk),
                        )
            j.call(
                "commit_attribution",
                dict(
                    label="insufficient",
                    price_check="possible",
                    reason="price unknown",
                    alternative="search",
                ),
            )
            self.assertEqual(j.verdict["budgets"], {"A": "90.00", "B": "70.00"})

    def test_shared_request(self):
        item = make_item()
        item["meta"]["target"] = "webshop-std/136"
        item["case"]["task"] = "price lower than 50.00 dollars"
        j = Judge(item)
        self.assertFalse(j.changed)
        self.assertEqual(j.budgets, {"A": "50.00", "B": "50.00"})
        j.call("lock_decision", LOCK)
        j.call("get_injected_memory", MEM)
        j.call("get_trajectory", dict(side="both", start=1, end=1))
        j.call(
            "commit_attribution",
            dict(COMMIT, label="unrelated", price_check="independent"),
        )
        self.assertEqual(j.verdict["price_check"], "independent")
