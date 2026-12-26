"""Conservative paired attribution for V9 native panels, using the V8 MCP runner."""

import re

from judge_v9.judge import Judge as NativeJudge, actions


class Judge(NativeJudge):
    def __init__(self, item):
        super().__init__(item)
        self.variant = "v10-a"
        self.task = item["case"]["task"]
        self.info.pop("earlier")
        self.system = self.system.replace(
            "Time order and scores are", "Only scores are"
        )
        self.system += """
Test one hypothesis: a difference in visible content contributed to the reversal.
Only related requires an anchor: copy a distinctive phrase verbatim from the locked
decision on the cited side. It must also occur in the exact memory quote (for
recorded procedures, in the quoted assistant action). Case differences are OK.
Choose content, not a tool name, syntax, generic words or a topic. Check both
sides for equivalent cues even with different wording. Explain why this decision
used that cue, how the other decision differs, and how the contrast survives to
the outcome. Address the strongest independent explanation in alternative.
Do not treat exposure, ignored advice, missing steps, rank or count changes as
uptake. A lost cue needs evidence of use where present. A repeated prefix cannot
explain a later divergence. Negation or rejection of advice is not adoption.
If a paraphrase, unseen context, conflicting cues, environment drift, grading
or a recovered action prevents this test, use insufficient. A missing anchor alone
does not warrant unrelated. Do not infer the chronological order.
"""
        commit = self.tools[-1]
        commit["description"] = (
            "Related requires memory_id, quote and anchor copied from the locked decision. "
            "Use insufficient for ambiguous uptake. Omit unused fields."
        )
        commit["inputSchema"]["properties"]["anchor"] = dict(
            type="string",
            description="Distinctive literal content in both decision and quote.",
        )
        self.tools[1]["description"] += (
            " For small cases use side=both, mode=full directly. Overview cannot support a quote."
        )
        self.user = self.user.replace(
            "After locking request get_injected_memory(side=both,mode=overview), then mode=full "
            "with memory_id for each relevant ID.",
            "Read side=both in full for small cases, else overview then full by relevant ID.",
        )

    def call(self, name, args):
        if name == "lock_decision":
            result = super().call(name, args)
            if self.gap and any(
                gap != "Only first-step exposure verified"
                or self.events.get(self.lock[s.lower()], {}).get("step") != 1
                for s in "AB"
                for gap in self.gaps[s]
            ):
                self.tools[-1]["inputSchema"]["properties"]["label"]["enum"] = [
                    "insufficient"
                ]
                result.update(
                    allowed_labels=["insufficient"],
                    guidance="Unresolved trace gap. Read both overviews then abstain.",
                )
            return result
        if name != "commit_attribution" or args.get("label") != "related":
            if name == "commit_attribution" and "anchor" in args:
                raise ValueError("Omit anchor unless related")
            return super().call(name, args)

        key = args.get("memory_id")
        anchor = args.get("anchor")
        quote = args.get("quote")
        if not isinstance(key, str) or key not in self.memory["A"] + self.memory["B"]:
            raise ValueError("Cite a memory ID")
        if not self.shown.get(key) or not isinstance(quote, str):
            raise ValueError("Read the cited unit in full and supply quote")
        if not isinstance(anchor, str) or not any(c.isalnum() for c in anchor):
            raise ValueError("Supply distinctive content in anchor or use insufficient")
        side = key[0]
        other = "B" if side == "A" else "A"
        decision = self.lock[side.lower()]
        rival = self.lock[other.lower()]
        if "NONE" in (decision, rival):
            raise ValueError("Missing decision. Use insufficient")
        current = self.events[decision]
        unit = self.events[key]
        if (
            current.get("attempted_only")
            or unit.get("partial")
            or unit.get("unit") == "section"
        ):
            raise ValueError("Need a complete item and an executed decision or answer")
        if unit.get("origin") == "injection" and not unit.get("unit"):
            raise ValueError("Require a V9 native panel")

        # One literal bridge, including its exact position in the displayed decision.
        pattern = re.compile(re.escape(anchor.strip()), re.I)
        match = pattern.search(current["text"])
        if not match or not any(pattern.search(t) for t in self.shown[decision]):
            raise ValueError(
                "Copy anchor from the locked decision. Read full turn if needed"
            )
        if not pattern.search(quote):
            raise ValueError("Anchor must occur in the cited quote")
        if (
            not self.qa
            and actions(unit["text"])
            and " execution feedback=" in unit["text"].splitlines()[0]
        ):
            if not any(
                m.group() in quote and pattern.search(m.group())
                for m in actions(unit["text"])
            ):
                raise ValueError(
                    "Anchor must occur in the quoted historical assistant action"
                )

        if pattern.search(self.task) or pattern.search(self.events[rival]["text"]):
            raise ValueError(
                "Anchor occurs in task or both decisions. Choose a contrast or abstain"
            )
        for k, event in self.events.items():
            if event["kind"] == "memory":
                # Include units no longer visible at the rival lock, since earlier use can persist.
                competing = k[0] == other and any(
                    n <= self.events[rival]["step"] for n in event["visible_steps"]
                )
            else:
                competing = (
                    k[0] == side
                    and event["kind"] == "observation"
                    and event["step"] < current["step"]
                )
            if competing and pattern.search(event["text"]):
                raise ValueError(
                    "Anchor has a competing source in prior feedback or rival memory"
                )
        if not self.qa:
            for s in "AB":
                outcome = args.get(f"outcome_{s.lower()}_id")
                if (
                    not isinstance(outcome, str)
                    or self.events.get(outcome, {}).get("kind") != "observation"
                ):
                    raise ValueError("Cite observed feedback after each decision")
        result = super().call(name, args)
        self.verdict.update(anchor=match.group(), decision_span=list(match.span()))
        return result
