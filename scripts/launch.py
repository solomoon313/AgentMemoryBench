"""Resolve the experiment once before starting the method-specific interpreter."""

import argparse
import json
import os
import shlex
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from agentmemorybench.memories.registry import METHODS


from scripts.service_config import load_services


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "suite", choices=["check", "smoke", "stage1", "stage2", "single", "replay", "transfer", "oracle-qa"]
    )
    parser.add_argument("--config", type=Path, default=Path("configs/qwen38-27b.toml"))
    parser.add_argument("--services", type=Path, default=Path("configs/services.toml"))
    parser.add_argument("--memory", required=True, choices=[*METHODS, "oracle"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plans-from", type=Path)
    args, flags = parser.parse_known_args()
    with args.config.open("rb") as f:
        agent = tomllib.load(f)["agent"]
    services = load_services(args.services)
    if args.memory == "oracle" and args.suite not in ("transfer", "oracle-qa"):
        parser.error("Use transfer or oracle-qa")
    if args.suite == "oracle-qa" and args.memory != "oracle":
        parser.error("oracle-qa requires oracle")
    method = METHODS["none" if args.memory == "oracle" else args.memory]
    py = Path(method.venv) / "bin/python"
    if not py.is_file():
        parser.error(f"Run bash scripts/setup.sh {args.memory} first")
    if any(
        flag.split("=")[0] in {"--model", "--tokenizer", "--embedding-backend"} for flag in flags
    ):
        parser.error("Set model, tokenizer and embedding service in TOML")
    os.environ.update(
        AMB_SERVICES_JSON=json.dumps(services),
        AMB_BGE_TOKENIZER=services["embedding"]["tokenizer"],
        ANTHROPIC_BASE_URL=agent["base_url"],
        MEM0_TELEMETRY="False",
        PATH=str(Path(".venv/node_modules/.bin").resolve()) + os.pathsep + os.environ["PATH"],
    )
    os.environ.setdefault("ANTHROPIC_API_KEY", "local")
    hosts = [
        urlsplit(s["base_url"]).hostname
        for s in services.values()
        if s.get("provider") != "siliconflow"
    ]
    for key in ("NO_PROXY", "no_proxy"):
        os.environ[key] = ",".join(filter(None, [os.getenv(key), "localhost", "127.0.0.1", *hosts]))
    if args.suite in ("replay", "transfer", "oracle-qa"):
        if not args.output or args.plans_from:
            parser.error("Evaluation needs --source SUITE and a separate --output directory")
        os.execl(
            str(py),
            str(py),
            "-u",
            "-m",
            "scripts." + args.suite.replace("-", "_"),
            "--memory",
            args.memory,
            "--model",
            agent["model"],
            "--tokenizer",
            agent["tokenizer"],
            "--output",
            str(args.output),
            *flags,
        )
    if args.suite == "check":
        if not method.role or flags:
            parser.error(
                "Use smoke for baselines without a memory LLM. check takes no batch flags."
            )
        if args.memory == "xskill":
            os.execl(
                str(py),
                str(py),
                "-m",
                "pytest",
                "-q",
                "tests/test_xskill_trajectory.py",
                "tests/test_xskill_online.py",
            )
        name = args.memory + ("_memory" if args.memory in ("everos", "reme") else "")
        os.execl(str(py), str(py), "-m", f"scripts.checks.check_{name}")

    root = Path(os.getenv("AMB_OUTPUT_ROOT", agent["output"]))
    if args.output:
        dest = args.output
    elif method.role:
        folder = "xskill-v12" if args.memory == "xskill" else args.memory
        dest = root / ("memory-" + services["memory"]["model"].split("/")[-1]) / folder
    else:
        dest = root / "baselines" / args.memory
    plans = args.plans_from
    if args.suite == "single" and not plans:
        plans = dest / "stage1"
    if (
        not plans
        and method.role
        and args.suite != "smoke"
        and not (dest / args.suite / "batch.json").exists()
    ):
        plans = root / "b012" / args.suite
        if not (plans / "batch.json").is_file():
            parser.error(f"Missing B012 plans at {plans}. Specify --plans-from.")
    if plans:
        flags.extend(["--plans-from", str(plans)])
    overrides = [
        f"AMB_{role.upper()}_URL={spec['base_url']}"
        for role, spec in services.items()
        if os.getenv(f"AMB_{role.upper()}_URL")
    ]
    os.environ["AMB_RESUME_COMMAND"] = shlex.join(
        [
            "env",
            *overrides,
            "bash",
            "scripts/run.sh",
            *sys.argv[1:],
            *([] if args.output else ["--output", str(dest)]),
        ]
    )
    os.execl(
        str(py),
        str(py),
        "-u",
        "-m",
        "agentmemorybench.batch",
        args.suite,
        "--memory",
        args.memory,
        "--model",
        agent["model"],
        "--tokenizer",
        agent["tokenizer"],
        "--output",
        str(dest),
        *flags,
    )


if __name__ == "__main__":
    main()
