"""Online ACE: the benchmark agent generates, upstream Reflector and Curator learn."""

import json
import time
from contextlib import nullcontext

from ... import siliconflow
from ..base import MemoryEvent, MemoryItem, MemoryQuery, MemoryUsage
from ..retrieval import history_text
from . import REVISION

MODEL = "Qwen/Qwen3-14B"
PROTOCOL = "ace-online-no-gt-v1"


class ACE:
    def __init__(self, ctx):
        import amb_ace
        from amb_ace import playbook_utils
        from amb_ace.ace import ACE as Upstream
        from amb_ace.ace import Curator, Reflector
        from openai import OpenAI

        if amb_ace.REVISION != REVISION:
            raise ValueError("Run bash scripts/run_ace.sh setup to install the pinned ACE revision")
        self.utils = playbook_utils
        self.folder = ctx.run / "playbook"
        self.folder.mkdir(exist_ok=True)
        self.budget = ctx.memory_tokens
        self.total = len(ctx.plan["events"])
        self.slots = ctx.slots
        if ctx.completed:
            path = self.folder / f"{len(ctx.completed) - 1:06d}.json"
            self.state = json.loads(path.read_text(encoding="utf8"))["state"]
        else:
            self.state = dict(
                text=Upstream._initialize_empty_playbook(self), next_id=1, positions=[]
            )
        self.client = OpenAI(
            base_url=siliconflow.BASE_URL,
            api_key=siliconflow.api_key("ACE"),
            timeout=110,
            max_retries=0,
        )
        self.reflector = Reflector(self.client, "siliconflow", MODEL)
        self.curator = Curator(self.client, "siliconflow", MODEL)

    def close(self):
        self.client.close()

    def search(self, query: MemoryQuery, *, usage: MemoryUsage):
        # One whole playbook in its original section order, no dense retrieval.
        if not self.state["positions"]:
            return []
        return [MemoryItem(self.state["text"], tuple(self.state["positions"]))]

    def _call(self, operation, usage, **kwargs):
        from openai import APIStatusError

        with self.slots if self.slots is not None else nullcontext():
            try:
                *output, info = operation(use_ground_truth=False, use_json_mode=True, **kwargs)
            except APIStatusError as exc:
                siliconflow.check_account_error(exc, "ACE")
                raise
        usage.add_llm(info["prompt_num_tokens"], info["response_num_tokens"])
        return output, info

    def update(self, event: MemoryEvent, *, usage: MemoryUsage):
        i = event.position
        path = self.folder / f"{i:06d}.json"
        reflection_path = self.folder / f"{i:06d}.reflection.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf8"))
            self.state = saved["state"]
            usage.actual_writes = len(saved["operations"])
            if not usage.llm_calls:
                usage.llm_calls, usage.llm_input_tokens, usage.llm_output_tokens = saved["usage"]
            return

        # Every event takes the same path, including unscored dialogue.
        question = event.messages[0]["content"]
        interaction = history_text(event)
        last = event.messages[-1]
        predicted = last.get("content") if last["role"] == "assistant" else None
        feedback = "Not provided" if event.feedback is None else f"Reward: {event.feedback:g}"
        if reflection_path.exists():
            cached = json.loads(reflection_path.read_text(encoding="utf8"))
            reflection, tags = cached["reflection"], cached["tags"]
            if not usage.llm_calls:
                usage.llm_calls, usage.llm_input_tokens, usage.llm_output_tokens = cached["usage"]
        else:
            (reflection, tags), _ = self._call(
                self.reflector.reflect,
                usage,
                question=question,
                reasoning_trace=interaction,
                predicted_answer=predicted or "Not provided",
                ground_truth=None,
                environment_feedback=feedback,
                bullets_used=self.state["text"],
                call_id=f"reflect_{i}",
            )
            try:
                data = json.loads(reflection)
            except json.JSONDecodeError as exc:
                raise RuntimeError("ACE Reflector returned invalid JSON") from exc
            if not isinstance(data, dict) or not isinstance(data.get("bullet_tags"), list):
                raise RuntimeError("ACE Reflector response lacks bullet_tags")
            cached = dict(
                reflection=reflection,
                tags=tags,
                usage=[usage.llm_calls, usage.llm_input_tokens, usage.llm_output_tokens],
            )
            reflection_path.write_text(json.dumps(cached, ensure_ascii=False), encoding="utf8")

        tagged = self.utils.update_bullet_counts(self.state["text"], tags)
        (operations,), info = self._call(
            self.curator.propose_operations,
            usage,
            current_playbook=tagged,
            recent_reflection=reflection,
            question_context=question,
            current_step=i + 1,
            total_samples=self.total,
            token_budget=self.budget,
            playbook_stats=self.utils.get_playbook_stats(tagged),
            call_id=f"curate_{i}",
        )
        # The upstream proposer also returns [] after a parse failure.
        if not operations:
            try:
                self.curator._extract_and_validate_operations(info["response"])
            except (ValueError, KeyError, TypeError) as exc:
                raise RuntimeError("ACE Curator returned invalid operations") from exc
        text, next_id = self.utils.apply_curator_operations(
            tagged, operations, self.state["next_id"]
        )
        positions = self.state["positions"] + ([i] if operations else [])
        state = dict(text=text, next_id=next_id, positions=positions)
        before = time.monotonic()
        saved = dict(
            state=state,
            operations=operations,
            usage=[usage.llm_calls, usage.llm_input_tokens, usage.llm_output_tokens],
        )
        path.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf8")
        self.state = state
        usage.actual_writes = len(operations)
        usage.snapshot_elapsed_s = time.monotonic() - before
