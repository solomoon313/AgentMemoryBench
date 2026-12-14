"""Score a LoCoMo prediction file using the unmodified LoCoMo-Refined CLI."""

import argparse
import os
import subprocess
import sys
from getpass import getpass
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / ".venv/locomo-refined/src"
BASE_URL = "https://api.siliconflow.cn/v1"
MODEL = "Qwen/Qwen3-14B"


def score(questions: Path, predictions: Path, output: Path) -> None:
    if not (SRC / "evaluate.py").is_file():
        raise SystemExit("Run bash scripts/setup_judge.sh first.")
    key = os.getenv("SILICONFLOW_API_KEY") or getpass("SiliconFlow API key (hidden): ")
    if not key.strip():
        raise SystemExit("SILICONFLOW_API_KEY is required.")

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
            "EVALUATOR_API_KEY": key.strip(),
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
