"""Conservative literal-uptake comparator for V9 native panels."""

from judge_v8.judge import TEXT
from judge_v9.judge import Judge as NativeJudge, actions


def normal(text):
    return " ".join(text.casefold().split())


class Judge(NativeJudge):
    def __init__(self, item):
        # Stable partition for display only. Preserve source IDs and turn visibility.
        case = dict(item["case"])
        for s in "AB":
            events = sorted(case[s]["events"], key=lambda e: e["kind"] == "memory")
            case[s] = dict(case[s], events=events)
        super().__init__(dict(item, case=case))
        self.variant = "candidate_b"
        self.task = case["task"]
        lock, _, _, commit = self.tools
        lock["description"] = (
            "Freeze decision IDs and exact distinctive substrings from each decision. "
            "Omit an anchor if no diagnostic phrase exists. Returns matching unit IDs."
        )
        lock["inputSchema"]["properties"].update(anchor_a=TEXT, anchor_b=TEXT)
        fields = commit["inputSchema"]["properties"]
        fields["mechanism"] = dict(
            type="string",
            enum=[
                "adoption",
                "independent",
                "omission",
                "shared",
                "ambiguous",
                "confound",
                "incomplete",
                "indirect",
            ],
        )
        fields["challenge"] = dict(
            type="string",
            minLength=1,
            description="For adoption explain why the strongest rival fits less well.",
        )
        commit["inputSchema"]["required"].append("mechanism")
        if self.qa:
            commit["inputSchema"]["required"].append("scoring_review")
        if self.gap or (self.webshop and self.changed):
            fields["label"]["enum"] = ["insufficient"]
        self.system = (
            self.system.replace(
                "Time order and scores are revealed after locking.",
                "Time order and explicit scores stay hidden throughout.",
            ).replace("After lock, use the recorded environment scores.", "")
            + """
Before memory access, freeze a diagnostic exact phrase per decision (anchor_a, anchor_b).
Pick the most specific fact or executed operation, never generic verbs, boilerplate,
tool syntax, a topic, or a completion claim. Read truncated decisions if necessary.
Related requires mechanism=adoption. Quote a full proposition or historical action
containing the frozen phrase. Check role, negation, conditions, later corrections,
equivalent cues on the opposite side and other sources. Explain why that actual choice
matters for the outcome, give the strongest rival and resolve it in challenge.
If both sides have competing persuasive links, abstain. Do not infer use from availability.
Ignoring a correct step or stopping before it is omission, not evidence of adoption.
Unrelated requires mechanism=independent and an observed independent explanation.
Otherwise use insufficient with omission/shared/ambiguous/confound/incomplete/indirect.
Use indirect for possible paraphrase or workflow transfer without an exact match.
A trace gap or changed shopping request forces insufficient. Never modify an anchor.
"""
        )
        self.user = self.user.replace(
            "First lock_decision with a short reason.",
            "Lock decisions and anchors before memory. Inspect both sides. "
            "Prioritize returned candidate IDs. No candidate means no adoption claim.",
        )

    def call(self, name, args):
        if name == "lock_decision":
            for s in "ab":
                field = "anchor_" + s
                if field in args and (
                    not isinstance(args.get(s), str)
                    or not isinstance(args[field], str)
                    or not any(
                        args[field] in part for part in self.shown.get(args.get(s), [])
                    )
                ):
                    raise ValueError(
                        f"{field} must occur exactly in a displayed decision or omit it"
                    )
            response = super().call(name, args)
            self.candidates = {}
            self.screen = {}
            for s in "AB":
                anchor = normal(args.get("anchor_" + s.lower(), ""))
                if not anchor:
                    self.screen[s] = "no anchor"
                    continue
                d = args[s.lower()]
                decision = self.events[d]
                if (
                    decision.get("text_exit")
                    or len(anchor) < 4
                    or anchor in normal(self.task)
                ):
                    self.screen[s] = "exit, short or supplied by task"
                    continue
                other = "B" if s == "A" else "A"
                if any(
                    anchor in normal(e["text"])
                    for k, e in self.events.items()
                    if e["kind"] != "memory"
                    and (
                        (k[0] == s and int(k[1:]) < int(d[1:]))
                        or (k[0] == other and k in self.decisions[other])
                    )
                ):
                    self.screen[s] = "already observed or shared behavior"
                    continue
                hits = []
                for side in "AB":
                    locked = args[side.lower()]
                    if locked == "NONE":
                        continue
                    step = self.events[locked]["step"]
                    for k in self.memory[side]:
                        e = self.events[k]
                        if (
                            e["step"] <= step
                            and step in e["visible_steps"]
                            and anchor in normal(e["text"])
                        ):
                            hits.append(k)
                self.screen[s] = hits
                if len(hits) == 1 and hits[0][0] == s:
                    e = self.events[hits[0]]
                    if not e.get("partial") and e.get("unit") not in (
                        "unsplit",
                        "section",
                    ):
                        self.candidates[hits[0]] = anchor
            self.force_abstain = (
                len(self.candidates) > 1
                or self.gap
                or (self.webshop and self.changed)
                or "NONE" in (args["a"], args["b"])
            )
            if self.force_abstain or not self.candidates:
                self.candidates.clear()
                response["allowed_labels"] = [
                    x for x in response["allowed_labels"] if x != "related"
                ]
            if self.force_abstain or self.candidates:
                response["allowed_labels"] = [
                    x for x in response["allowed_labels"] if x != "unrelated"
                ]
            response.pop("scores")
            response.pop("earlier")
            return dict(response, candidates=list(self.candidates), screen=self.screen)

        if name != "commit_attribution" or not self.lock:
            return super().call(name, args)
        label = args.get("label")
        mechanism = args.get("mechanism")
        if (label == "related") != (mechanism == "adoption") or (
            label == "unrelated"
        ) != (mechanism == "independent"):
            raise ValueError(
                "Use related/adoption, unrelated/independent or insufficient/other"
            )
        if label == "related":
            k = args.get("memory_id")
            if (
                not isinstance(k, str)
                or k not in self.candidates
                or not args.get("challenge")
            ):
                raise ValueError(
                    "Need one eligible candidate and challenge. Otherwise abstain"
                )
            anchor = self.candidates[k]
            quote = args.get("quote")
            if not isinstance(quote, str) or anchor not in normal(quote):
                raise ValueError("Quote must include frozen phrase")
            steps = actions(self.events[k]["text"])
            if (
                steps
                and not self.qa
                and not any(
                    m.group() in quote and anchor in normal(m.group()) for m in steps
                )
            ):
                raise ValueError(
                    "Frozen phrase must occur inside a quoted historical action"
                )
        if label == "unrelated" and (self.force_abstain or self.candidates):
            raise ValueError(
                "Insufficient required due to unresolved evidence or confound"
            )
        result = super().call(name, args)
        self.verdict.update(
            mechanism=mechanism,
            challenge=args.get("challenge"),
            screen=self.screen,
            candidates=list(self.candidates),
        )
        if label == "related":
            self.verdict.update(
                anchor=self.lock["anchor_" + k[0].lower()],
                exposure_step=self.events[self.lock[k[0].lower()]]["step"],
                prediction="Lower frequency of the locked behavior after unit removal",
                predicted_sr_change="decrease"
                if self.verdict["effect"] == "help"
                else "increase",
            )
        return result
