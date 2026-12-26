import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from .pilot import analyze, interval, CASES, ARMS, BLOCKS
from .reliability import sample, score, development, V9_DEV


class Pilot(TestCase):
    def setUp(self):
        self.rows = []
        for b in BLOCKS:
            for i, g in enumerate(ARMS):
                for c in CASES:
                    j = len(self.rows) + 1
                    self.rows.append(
                        dict(
                            case_id=c,
                            group=g,
                            order=i + 1,
                            block=b,
                            global_order=j,
                            trial_id=str(j),
                            mode="mock",
                            config_sha256="f" * 64,
                            memory_sha256=str(i) * 64,
                            reward=(1, 0.5, 0)[i],
                            success=i == 0,
                        )
                    )

    def test_extremes(self):
        self.assertAlmostEqual(interval(0)[1], 1 - 0.025**0.1)
        self.assertAlmostEqual(interval(5)[0], 0.1870860284)
        out = analyze(self.rows[::-1])
        self.assertEqual(out["mode"], "mock")
        case = out["cases"][CASES[0]]
        self.assertEqual(case["arms"]["removal"]["sr"], 0)
        result = case["contrasts"]["original_minus_removal"]
        self.assertEqual(result["delta_pp"], 100)
        self.assertAlmostEqual(result["holm_p"], 6 / 512)
        self.assertLess(result["simultaneous95_pp"][0], 20)
        tied = case["contrasts"]["removal_minus_replacement"]
        self.assertEqual(tied["sign_p"], 1)
        self.assertLess(tied["simultaneous95_pp"][0], 0)

    def test_reject(self):
        for a in [self.rows[:-1], self.rows + self.rows[:1]]:
            with self.assertRaises(ValueError):
                analyze(a)
        for patch in [
            dict(success=False),
            dict(reward=float("nan")),
            dict(group="removal"),
            dict(mode="native"),
            dict(config_sha256="a" * 64),
            dict(order=3),
            dict(global_order=4),
            dict(memory_sha256="e" * 64),
            dict(trial_id="2"),
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                analyze([self.rows[0] | patch] + self.rows[1:])

    def test_discordance(self):
        for r in self.rows:
            if r["group"] in {"original", "removal"}:
                r["success"] = (r["block"] <= 6) == (r["group"] == "original")
                r["reward"] = int(r["success"])
        d = analyze(self.rows)["cases"][CASES[0]]["contrasts"]["original_minus_removal"]
        self.assertEqual((d["wins"], d["losses"], d["delta_pp"]), (6, 4, 20))


class Holdout(TestCase):
    def test_opposite_sides(self):
        m = dict(
            eligible=1,
            selected=[
                dict(
                    id="x",
                    N=1,
                    method="m",
                    kind="qa",
                    direction="loss",
                    review=False,
                    weight=1,
                )
            ],
        )
        a = dict(
            id="x",
            r1="related",
            r2="related",
            reference="related",
            prediction="related",
            reference_side="A",
            prediction_side="B",
        )
        scores = score(m, [a])["metrics"]
        self.assertEqual(scores["label_three_way"]["estimate"], 1)
        self.assertEqual(scores["strict_three_way"]["estimate"], 0)
        self.assertEqual(scores["same_side_given_both_related"]["estimate"], 0)
        a["reference_side"] = "B"
        self.assertEqual(score(m, [a])["metrics"]["strict_three_way"]["estimate"], 1)
        del a["reference_side"]
        with self.assertRaises(ValueError):
            score(m, [a])

    def test_development(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "panel.jsonl"
            p.write_text(json.dumps(dict(meta=dict(target="db/1"))))
            index = root / "index.json"
            index.write_text(json.dumps({k: dict(target="db/2") for k in V9_DEV}))
            result = root / "m" / "results"
            result.mkdir(parents=True)
            (result / "attempt.json").write_text(
                json.dumps(dict(meta=dict(target="db/3"), error="timeout"))
            )
            audit = root / "audit.csv"
            audit.write_text(
                "id,target\n" + "".join(f"{i},db/{i + 4}\n" for i in range(17))
            )
            extra = root / "extra.json"
            extra.write_text('["db/21"]')
            dev = development([p], [root], [index], audit, [extra])
            self.assertEqual(
                set(dev),
                {f"db/{i}" for i in range(1, 22)}
                | {"conv-41#q0066", "alfworld/82", "alfworld-std/82"},
            )
            audit.write_text("id,target\n")
            with self.assertRaises(ValueError):
                development([p], [root], [index], audit, [])
            items = []
            for i, t in enumerate(
                ["alfworld-std/82", "alfworld/82", "conv-41#q0066", "db/22"]
            ):
                key = f"new{i}"
                raw = json.dumps(
                    dict(
                        id=key,
                        meta=dict(
                            target=t, method="m", kind="execution", direction="loss"
                        ),
                    )
                ).encode()
                (root / "m" / (key + ".json")).write_bytes(raw)
                items.append(dict(id=key, digest=sha256(raw).hexdigest(), review=False))
            (root / "m" / "panel.json").write_text(json.dumps(dict(items=items)))
            self.assertEqual(
                [r["target"] for r in sample(root, ["other"], 42, 2)["selected"]],
                ["db/22"],
            )

    def test_draw_score(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for method in ["one", "two"]:
                folder = root / method
                folder.mkdir()
                items = []
                for i in range(7):
                    key = method + str(i)
                    raw = json.dumps(
                        dict(
                            id=key,
                            meta=dict(
                                method=method,
                                target=f"db/{i}",
                                kind="execution",
                                direction="gain",
                            ),
                        )
                    ).encode()
                    (folder / (key + ".json")).write_bytes(raw)
                    items.append(
                        dict(id=key, digest=sha256(raw).hexdigest(), review=i == 6)
                    )
                (folder / "panel.json").write_text(json.dumps(dict(items=items)))
            m = sample(root, ["db/0", "db/1"], 12, 2)
            self.assertEqual(m, sample(root, ["db/0", "db/1"], 12, 2))
            self.assertEqual(
                (m["frame"], m["eligible"], len(m["selected"])), (14, 10, 6)
            )
            self.assertFalse(
                any(r["target"] in m["excluded_targets"] for r in m["selected"])
            )
            reviews = []
            for r in m["selected"]:
                gold = "insufficient" if r["review"] else "related"
                reviews.append(
                    dict(
                        id=r["id"],
                        r1=gold,
                        r2=gold,
                        reference=gold,
                        reference_side="A",
                        prediction_side="A",
                        prediction="review" if r["review"] else "related",
                    )
                )
            out = score(m, reviews)
            self.assertEqual(out["human_kappa"], 1)
            self.assertEqual(out["metrics"]["accepted"]["estimate"], 0.8)
            self.assertIsNone(out["metrics"]["false_positive_rate"]["estimate"])
            next(a for a in reviews if a["prediction"] == "related")["prediction"] = (
                "error"
            )
            metrics = score(m, reviews)["metrics"]
            self.assertEqual(metrics["recall"]["estimate"], 0.75)
            self.assertGreater(metrics["recall"]["linearized_se"], 0)
            with self.assertRaises(ValueError):
                score(m, reviews[:-1])
            (folder / (key + ".json")).write_text("{}")
            with self.assertRaises(ValueError):
                sample(root, ["db/0"], 12, 2)
