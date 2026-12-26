"""Audit native units under the same V8 blind assignment and decision lock."""

import re
from judge_v8.judge import Judge as V8, compact, tool, TEXT, SIDE


def actions(text):
    return list(re.finditer(r"(?m)^assistant: [^\n]+", text))


class Judge(V8):
    def __init__(self, item):
        super().__init__(item)
        self.variant = "v9.1"
        self.gap = any(self.gaps.values())
        if self.gap:
            self.tools[-1]["inputSchema"]["properties"]["label"]["enum"] = [
                "related",
                "insufficient",
            ]
        self.tools[1] = tool(
            "get_injected_memory",
            "overview lists IDs and previews only. full returns one complete visible unit by memory_id, or all on side if omitted. Read both sides.",
            "side mode",
            side=SIDE,
            mode=dict(type="string", enum=["overview", "full"]),
            memory_id=TEXT,
        )
        self.tools[-1]["inputSchema"]["properties"]["last_action"] = dict(
            type="string",
            description="For related trajectory evidence copy last_recorded_action exactly, including assistant: prefix.",
        )
        self.system += """
During lock, describe observable actions only. Do not guess which action was correct.
After lock, use the recorded environment scores. A text claim of completion is not confirmation.
Treat each returned memory ID as one unit. Never merge different items into one episode.
A task description or a success label cannot establish how the agent acted.
For Related first read the entire cited unit. Quote the exact distinctive behavior or fact that supports the claim.
For a recorded procedure, quote a whole assistant action line including its assistant: prefix and copy last_recorded_action exactly into last_action.
Check all later actions in that unit for counterevidence. If the historical sequence continues beyond the stopping point, do not claim it stopped there.
An item marked partial has only the injected part. An unsplit block has unknown boundaries.
Do not infer the final step from partial or unsplit evidence. Abstain if evidence contradicts the explanation.
"""
        guide = (
            "A permanent trace gap rules out unrelated even after full reads. Inspect relevant "
            "units only. Use insufficient if there is no supported distinctive cue."
            if self.gap
            else "For unrelated read all in full."
        )
        self.user = self.user.replace(
            "Read both memories in one call for small cases.",
            "After locking request get_injected_memory(side=both,mode=overview), then mode=full "
            "with memory_id for each relevant ID. " + guide,
        )

    def call(self, name, args):
        if name == "lock_decision":
            result = super().call(name, args)
            result["allowed_labels"] = self.tools[-1]["inputSchema"]["properties"]["label"]["enum"]
            result["permanent_gap"] = self.gap
            return result
        if name == "commit_attribution" and args.get("label") == "unrelated" and self.gap:
            raise ValueError(
                "Permanent trace gap. More reads cannot resolve it. Cite supported related evidence or use insufficient."
            )
        if name == "get_injected_memory":
            if self.verdict or not self.lock:
                raise ValueError("Lock first; stop after commit")
            side = args.get("side")
            mode = args.get("mode")
            key = args.get("memory_id")
            if (
                side not in ("A", "B", "both")
                or mode not in ("overview", "full")
                or set(args) - {"side", "mode", "memory_id"}
            ):
                raise ValueError("Use side A/B/both and mode overview/full, optional memory_id")
            sides = "AB" if side == "both" else side
            keys = [k for s in sides for k in self.memory[s]]
            if "memory_id" in args:
                if mode != "full" or key not in keys:
                    raise ValueError("Select a listed ID in full mode")
                keys = [key]
                sides = key[0]
            self.read_sides.update(sides)
            rows = []
            for k in keys:
                e = self.events[k]
                text = e["text"]
                row = dict(
                    id=k,
                    unit=e.get("unit", e.get("origin")),
                    chars=len(text),
                    visible=compact(e["visible_steps"]),
                    partial=e.get("partial", False),
                )
                if mode == "overview":
                    row["preview"] = text[:180]
                    steps = actions(text)
                    if steps:
                        row["last_recorded_action"] = steps[-1].group()
                else:
                    row["text"] = text
                    steps = actions(text)
                    if steps:
                        row["last_recorded_action"] = steps[-1].group()
                        row["recorded_action_count"] = len(steps)
                    self.shown[k].append(text)
                rows.append(row)
            return dict(rows=rows, unread=self.unread())

        if name == "commit_attribution" and args.get("label") == "related":
            key = args.get("memory_id")
            quote = args.get("quote")
            if (
                not isinstance(key, str)
                or key not in self.events
                or self.events[key]["kind"] != "memory"
                or not self.shown.get(key)
            ):
                raise ValueError("Read the cited memory in full first")
            e = self.events[key]
            steps = actions(e["text"])
            if e.get("unit") == "unsplit":
                raise ValueError("Unknown item boundaries; abstain or cite another item")
            if steps and not self.qa and " execution feedback=" in e["text"].splitlines()[0]:
                if e.get("partial"):
                    raise ValueError("Partial procedure; abstain or cite a complete item")
                if (
                    not isinstance(quote, str)
                    or not quote.strip()
                    or not any(step.group() in quote for step in steps)
                ):
                    raise ValueError(
                        "Quote a specific complete assistant: action line, including its prefix"
                    )
                if args.get("last_action") != steps[-1].group():
                    raise ValueError(
                        "Check the complete sequence. Copy last_recorded_action exactly or abstain"
                    )
            elif "last_action" in args:
                raise ValueError("Omit last_action for non-procedural evidence")
        elif name == "commit_attribution" and "last_action" in args:
            raise ValueError("Omit last_action for other labels")
        result = super().call(name, args)
        if name == "commit_attribution" and self.verdict["label"] == "related":
            self.verdict["last_action"] = args.get("last_action")
            self.verdict["unit_span"] = (
                [e["offset"], e["offset"] + len(e["text"])] if "offset" in e else None
            )
            self.verdict["unit_rank"] = e.get("rank")
        return result
