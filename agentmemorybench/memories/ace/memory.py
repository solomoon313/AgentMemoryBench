"""Online ACE: the benchmark agent generates, upstream Reflector and Curator learn."""

import json
import time
from contextlib import nullcontext

from ... import siliconflow
from ...services import MEMORY, thinking_off
from ..base import MemoryEvent, MemoryItem, MemoryQuery, MemoryUsage
from ..retrieval import history_text
from . import REVISION

MODEL = MEMORY.get("model", "Qwen/Qwen3-14B")
PROTOCOL = "ace-online-no-gt-v3"
RETRY_PENALTY = 1.05
RECOVERY_FIELDS = ("ace_fallback_calls", "ace_fallback_tokens")


class ACE:
    def __init__(self, ctx):
        import amb_ace
        from amb_ace import playbook_utils
        from amb_ace.ace import ACE as Upstream
        from amb_ace.ace import Curator, Reflector
        from openai import OpenAI

        if amb_ace.REVISION != REVISION:
            raise ValueError("Run bash scripts/setup.sh ace to install the pinned ACE revision")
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
            base_url=MEMORY.get("base_url", siliconflow.BASE_URL),
            api_key=siliconflow.api_key("ACE"),
            timeout=MEMORY.get("timeout", 110),
            max_retries=0,
        )
        self.retry_call = None
        self.penalty = None
        self.retry_penalty = RETRY_PENALTY
        self.metrics = dict.fromkeys(RECOVERY_FIELDS, 0)
        if MEMORY:
            # The pinned ACE adapter supplies SiliconFlow's thinking flag.
            create = self.client.chat.completions.create

            def configured(**kwargs):
                kwargs["extra_body"] = thinking_off(MEMORY["provider"])
                if self.penalty:
                    kwargs["extra_body"]["repetition_penalty"] = self.penalty
                response = create(**kwargs)
                self.finish = response.choices[0].finish_reason
                return response

            self.client.chat.completions.create = configured
        self.reflector = Reflector(self.client, "siliconflow", MODEL)
        self.curator = Curator(self.client, "siliconflow", MODEL)

    def close(self):
        self.client.close()

    def search(self, query: MemoryQuery, *, usage: MemoryUsage):
        # One whole playbook in its original section order, no dense retrieval.
        if not self.state["positions"]:
            return []
        return [MemoryItem(self.state["text"], tuple(self.state["positions"]))]

    def _visible_bullets(self, event):
        """Packing takes a prefix of the single book. Exclude a cut-off last bullet."""
        if event.kind == "session" or not event.injected_chars:
            return {}
        book = self.state["text"]
        bullets = {}
        current = None
        offset = 0
        # A bullet can span multiple lines, including a code example.
        for line in book.splitlines(keepends=True):
            if bullet := self.utils.parse_playbook_line(line):
                current = bullet["id"]
                bullets[current] = ""
            elif line.startswith("##"):
                current = None
            if current and line.strip():
                if offset + len(line.rstrip()) > event.injected_chars:
                    del bullets[current]
                    break
                bullets[current] += line
            offset += len(line)
        return bullets

    def _call(self, operation, usage, **kwargs):
        from openai import APIStatusError

        call_id = kwargs["call_id"]
        self.penalty = self.retry_penalty if self.retry_call == call_id else None
        self.finish = None
        with self.slots if self.slots is not None else nullcontext():
            try:
                *output, info = operation(use_ground_truth=False, use_json_mode=True, **kwargs)
            except APIStatusError as exc:
                siliconflow.check_account_error(exc, "ACE")
                raise
        self.retry_penalty = RETRY_PENALTY
        usage.add_llm(info["prompt_num_tokens"], info["response_num_tokens"])
        if self.penalty:
            self.metrics["ace_fallback_calls"] += 1
            self.metrics["ace_fallback_tokens"] += (
                info["prompt_num_tokens"] + info["response_num_tokens"]
            )
            print(f"ACE {call_id} fallback repetition_penalty={self.penalty}", flush=True)
        if MEMORY.get("provider") == "vllm":
            text = info["response"]
            whitespace_loop = len(text) >= 256 and sum(c.isspace() for c in text) >= 0.9 * len(text)
            if self.finish == "length" or whitespace_loop:
                try:
                    json.loads(text)
                except json.JSONDecodeError as exc:
                    self.retry_call = call_id
                    if self.penalty and call_id.startswith("reflect_"):
                        self.retry_penalty = 1.10
                    raise RuntimeError(
                        f"ACE {call_id} invalid JSON (finish={self.finish}, "
                        f"output_tokens={info['response_num_tokens']}, offset={exc.pos}); "
                        f"retry repetition_penalty={self.retry_penalty}"
                    ) from exc
        self.retry_call = None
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
            return saved.get("metrics")

        if not usage.llm_calls:
            self.metrics = dict.fromkeys(RECOVERY_FIELDS, 0)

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
                self.metrics.update(cached.get("metrics", {}))
        else:
            visible = self._visible_bullets(event)
            (reflection, tags), _ = self._call(
                self.reflector.reflect,
                usage,
                question="Observed conversation session." if event.kind == "session" else question,
                reasoning_trace=interaction,
                predicted_answer=predicted or "Not provided",
                ground_truth=None,
                environment_feedback=feedback,
                bullets_used="".join(visible.values()),
                call_id=f"reflect_{i}",
            )
            try:
                data = json.loads(reflection)
            except json.JSONDecodeError as exc:
                raise RuntimeError("ACE Reflector returned invalid JSON") from exc
            if not isinstance(data, dict) or not isinstance(data.get("bullet_tags"), list):
                if MEMORY.get("provider") == "vllm":
                    self.retry_call = f"reflect_{i}"
                    if self.penalty:
                        self.retry_penalty = 1.10
                raise RuntimeError("ACE Reflector response lacks bullet_tags")
            # Never credit IDs copied from examples, omitted by the budget or invented.
            tags = [
                tag
                for tag in tags
                if isinstance(tag, dict)
                and isinstance(bullet_id := tag.get("id") or tag.get("bullet"), str)
                and bullet_id in visible
            ]
            if data["bullet_tags"] != tags:
                data["bullet_tags"] = tags
                reflection = json.dumps(data, ensure_ascii=False)
            cached = dict(
                reflection=reflection,
                tags=tags,
                visible_ids=list(visible),
                metrics=self.metrics,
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
            metrics=self.metrics,
            retry_penalty=RETRY_PENALTY if MEMORY.get("provider") == "vllm" else None,
            usage=[usage.llm_calls, usage.llm_input_tokens, usage.llm_output_tokens],
        )
        path.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf8")
        self.state = state
        usage.actual_writes = len(operations)
        usage.snapshot_elapsed_s = time.monotonic() - before
        return self.metrics
