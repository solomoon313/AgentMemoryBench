"""Score LoCoMo online or from a prediction file with the pinned upstream evaluator."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
from contextlib import closing, contextmanager
from getpass import getpass
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / ".venv/locomo-refined/src"
BASE_URL = "https://api.siliconflow.cn/v1"
MODEL = "Qwen/Qwen3-14B"


class JudgePaused(RuntimeError):
    """The shared judge account needs attention before grading can continue."""


def judge_api_key() -> str:
    if not (SRC / "evaluate.py").is_file():
        raise SystemExit("Run bash scripts/setup_judge.sh first.")
    return siliconflow_api_key("Judge")


def siliconflow_api_key(role: str = "Embedding") -> str:
    env = "MEM0_SILICONFLOW_API_KEY" if role == "Mem0" else "SILICONFLOW_API_KEY"
    key = os.getenv(env) or getpass(f"{role} SiliconFlow API key (hidden): ")
    if not key.strip():
        raise SystemExit(f"{env} is required.")
    return key.strip()


def check_account_error(cause, role="Judge"):
    status = getattr(cause, "status_code", None)
    if status == 401:
        raise JudgePaused(f"{role}: SiliconFlow rejected the API key") from cause
    if status in (400, 402, 403):
        message = str(cause).lower()
        if (
            status == 402
            or str(getattr(cause, "code", "")) == "30001"
            or any(
                s in message
                for s in ("insufficient balance", "balance is insufficient", "余额不足")
            )
        ):
            raise JudgePaused(f"{role}: Insufficient SiliconFlow balance") from cause
        if any(
            s in message
            for s in (
                "invalid api key",
                "api key expired",
                "invalid token",
                "密钥无效",
                "密钥已过期",
            )
        ):
            raise JudgePaused(f"{role}: SiliconFlow rejected the API key") from cause


@contextmanager
def online_judge(questions: Path, *, judge_slots=None, global_pause=None):
    """Reuse one judge client and event loop across the stream's synchronous decisions."""
    key = judge_api_key()
    with questions.open(encoding="utf-8") as file:
        references = {row["qa_id"]: row for row in map(json.loads, file)}

    # The pinned upstream scripts import siblings by their bare module names.
    sys.path.insert(0, str(SRC))
    try:
        import evaluate
        from llm_judge import _get_judge

        name = evaluate.DEFAULT_LLM_JUDGE
        runtime = evaluate._configure_llm_runtime(
            llm_judge=name,
            evaluator_model=MODEL,
            evaluator_base_url=BASE_URL,
            evaluator_api_key=key,
        )
        judge = _get_judge(name)
    finally:
        sys.path.pop(0)

    # The pinned judge returns only a label. Observe completions before it drops
    # their usage, including all candidates and any repeated model responses.
    completions = []
    create = judge._create_completion

    async def counted(request):
        # References for the same QA can run concurrently on this event loop.
        # Yield while waiting so an earlier response can release its slot.
        if judge_slots is not None:
            while not judge_slots.acquire(False):
                if global_pause is not None and global_pause.is_set():
                    raise RuntimeError("Batch paused while waiting for judge")
                await asyncio.sleep(0.05)
        try:
            if global_pause is not None and global_pause.is_set():
                raise RuntimeError("Batch paused before judge request")
            response = await create(request)
        finally:
            if judge_slots is not None:
                judge_slots.release()
        completions.append(response.usage)
        return response

    # The pinned evaluator calls this hook before Tenacity sleeps. Hand the
    # failure back to the stream instead of nesting two retry loops.
    def defer_retry(state):
        cause = state.outcome.exception()
        check_account_error(cause)
        raise RuntimeError(
            f"LoCoMo judge request failed ({type(cause).__name__}): {cause}"
        ) from cause

    client = judge._get_client()
    client.max_retries = 0
    judge._log_retry = defer_retry
    judge._create_completion = counted
    with closing(asyncio.new_event_loop()) as loop:

        def grade(prediction: dict, *, usage: dict | None = None) -> dict:
            completions.clear()
            qa_id = prediction["qa_id"]
            # Use the same record construction and scoring as evaluate_public_predictions.
            (record,) = evaluate._merge_question_predictions(
                question_records=[references[qa_id]],
                predictions_by_id={qa_id: prediction},
                llm_judge=name,
                strict=True,
            )
            evaluation = evaluate._evaluate_public_record(
                record=record,
                enabled_metrics=set(evaluate.DEFAULT_PUBLIC_METRICS),
                judge_fn=None,
                llm_judge=name,
                llm_runtime=runtime,
            )
            try:
                row = loop.run_until_complete(evaluation)
            except Exception:
                # A question can have several concurrent reference answers.
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                raise
            if usage is not None:
                usage["judge_calls"] = len(completions)
                for field, key in (("prompt_tokens", "input"), ("completion_tokens", "output")):
                    values = [getattr(c, field, None) for c in completions]
                    usage[f"judge_{key}_tokens"] = None if None in values else sum(values)
            return row

        try:
            yield grade
        finally:
            judge._create_completion = create
            loop.run_until_complete(runtime.shutdown(name))
            # The pinned judge only calls aclose(). AsyncOpenAI exposes async close().
            if not client.is_closed():
                loop.run_until_complete(client.close())


def score(questions: Path, predictions: Path, output: Path) -> None:
    subprocess.run(
        [
            sys.executable,
            str(SRC / "evaluate.py"),
            "--questions-path",
            str(questions),
            "--predictions-path",
            str(predictions),
            "--output-path",
            str(output),
        ],
        env={
            **os.environ,
            "EVALUATOR_MODEL": MODEL,
            "EVALUATOR_API_BASE": BASE_URL,
            "EVALUATOR_API_KEY": judge_api_key(),
        },
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score(args.questions, args.predictions, args.output)
