"""Launch from AMB-E9-4 with PYTHONPATH pointing to the parent of intervention."""

import argparse
import json
import os
import random
import shutil
import subprocess
from contextlib import nullcontext
from functools import partial
from hashlib import sha256
from io import StringIO
from pathlib import Path
from time import time

from .source import ALF, MARIA, captured, digest_text, freeze, read, require

BASE = Path("/mnt/data/AgentMemoryBench/outputs/qwen38-27b")
GROUPS = ("original", "removal", "replacement")


def schedule(seed):
    rng = random.Random(seed)
    jobs = []
    for block in range(1, 11):
        cases = rng.sample([ALF, MARIA], 2)
        arms = {key: rng.sample(GROUPS, 3) for key in cases}
        for order in range(1, 4):
            for key in cases:
                group = arms[key][order - 1]
                jobs.append(
                    dict(
                        case_id=key,
                        group=group,
                        order=order,
                        block=block,
                        trial_id=f"{block:02d}-{key}-{group}",
                        global_order=len(jobs) + 1,
                    )
                )
    return jobs


def setup(args):
    import tomllib
    from scripts.service_config import load_services

    config = tomllib.loads(Path("configs/qwen38-27b.toml").read_text(encoding="utf8"))["agent"]
    services = load_services(Path("configs/services.toml"))
    require(services["judge"]["provider"] == "vllm", "Expected local E8 vLLM judge")
    os.environ.update(
        AMB_SERVICES_JSON=json.dumps(services),
        ANTHROPIC_BASE_URL=config["base_url"],
        PATH=str(Path(".venv/node_modules/.bin").resolve()) + os.pathsep + os.environ["PATH"],
    )
    os.environ.setdefault("ANTHROPIC_API_KEY", "local")
    from scripts.replay import Controller, digest
    from agentmemorybench.evaluation.locomo import SRC
    from tokenizers import Tokenizer

    tokenizer = Path(config["tokenizer"])
    encoder = Tokenizer.from_file(str(tokenizer))
    encoder.no_padding()
    encoder.no_truncation()
    runtime = dict(
        model=config["model"],
        agent_url=config["base_url"],
        judge=services["judge"],
        tokenizer_sha256=digest(tokenizer),
        encoder=encoder,
    )
    cases = {
        key: freeze(
            args.root,
            args.panel,
            key,
            lambda s: len(encoder.encode(s, add_special_tokens=False).ids),
            runtime,
        )
        for key in (ALF, MARIA)
    }
    del runtime["encoder"]
    runtime["source"] = {
        str(p): digest(p)
        for p in (
            Path(__file__),
            Path(__file__).with_name("source.py"),
            Path("scripts/replay.py"),
            Path("agentmemorybench/execution/event.py"),
            Path("agentmemorybench/agents/claude_code.py"),
            Path("agentmemorybench/evaluation/locomo.py"),
            SRC / "evaluate.py",
            SRC / "llm_judge.py",
        )
    }
    controller = Controller()
    runtime["controller"] = controller.base_url
    if not args.offline:
        require(
            "alfworld-std" in controller.list_workers()
            and "82" in map(str, controller.get_indices("alfworld-std")),
            "ALFWorld #82 unavailable",
        )
    for case in cases.values():
        cli = shutil.which(case["agent"]["executable"])
        require(cli is not None, "Install the original Claude Code executable")
        case["cli_sha256"] = digest(Path(cli))
        case["cli_version"] = subprocess.check_output([cli, "--version"], text=True).strip()
        edit = case["edit"]
        print(
            case["target"],
            edit["rank"],
            edit["replacement_source"],
            "tokens",
            edit["tokens"],
            "->",
            edit["replacement_tokens"],
        )
    return dict(mode="native", runtime=runtime, cases=cases)


def native_trial(folder, case, arm, grade):
    from scripts.replay import Event, Controller, run_stage

    pos = case["position"]
    stage = partial(
        run_stage,
        position=pos,
        total_events=case["total"],
        progress=None,
        retries=0,
        global_pause=None,
    )
    current = Event(pos, case["event"], folder, stage)

    def frozen(request):
        require(request == case["request"], "Fresh task differs from Replay")
        current.record.update(
            injected_chars=len(arm["text"]),
            injected_tokens=arm["tokens"],
            memory_sha256=arm["sha256"],
        )
        return arm["text"]

    current.prepare(
        frozen, case["agent"], Controller(), folder, grade, StringIO(), persist=True, first=True
    )
    return dict(record=current.record, score=current.score, grading=current.grading)


def mock_plan():
    cases = {}
    for key in (ALF, MARIA):
        items = dict(
            original="example\n\nshared", removal="shared", replacement="control\n\nshared"
        )
        cases[key] = dict(arms={g: dict(text=v, sha256=digest_text(v)) for g, v in items.items()})
    return dict(mode="mock", cases=cases)


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data, encoding="utf8")
    tmp.replace(path)


def inspect(folder, plan, job, config):
    row = read(folder / "result.json")
    case = plan["cases"][job["case_id"]]
    arm = case["arms"][job["group"]]
    expected = dict(job, mode=plan["mode"], config_sha256=config, memory_sha256=arm["sha256"])
    require(all(row[k] == v for k, v in expected.items()), "Trial identity mismatch")
    result = read(folder / "episode.json")
    rec = result["record"]
    path = folder / rec["trace"]
    require(
        sha256(path.read_bytes()).hexdigest() == row["trace_sha256"]
        and sha256((folder / "episode.json").read_bytes()).hexdigest() == row["episode_sha256"],
        "Episode or trace changed",
    )
    t = read(path)
    require(
        row["reward"] == rec["reward"]
        and row["success"] is (row["reward"] == 1)
        and type(row["reward"]) in (int, float)
        and 0 <= row["reward"] <= 1,
        "Reward drift",
    )
    if plan["mode"] == "native":
        require(
            row["initial_sha256"] == digest_text(json.dumps(t["initial"], sort_keys=True))
            and row["protocol"] == case["protocol"]
            and captured(t, arm["text"]) == (case["request"], case["protocol"]),
            "Model, prompt, tool or budget mismatch",
        )
        require(
            rec["position"] == case["position"] and rec["memory_sha256"] == arm["sha256"],
            "Restored wrong trial",
        )
        if job["case_id"] == ALF:
            require(
                f"{t['task']}/{t['index']}" == case["target"] and t["reward"] == row["reward"],
                "Wrong worker trace",
            )
        else:
            require(
                t["qa_id"] == case["target"]
                and t["cli"]["result"] == rec["cli"]["result"]
                and result["score"]["llm_score"] == row["reward"],
                "Wrong QA or judge trace",
            )
    return row


def execute(out, plan, grade=None, limit=60):
    config = sha256((out / "plan.json").read_bytes()).hexdigest()
    rows = []
    for job in plan["jobs"]:
        folder = out / job["trial_id"]
        new = not (folder / "result.json").exists()
        if new:
            if len(rows) >= limit or (out / "STOP").exists():
                break
            folder.mkdir(exist_ok=True)
            case = plan["cases"][job["case_id"]]
            arm = case["arms"][job["group"]]
            started = time()
            if plan["mode"] == "mock":
                write(folder / "mock.json", json.dumps(dict(mock=True, memory=arm["text"])))
                result = dict(record=dict(reward=job["global_order"] % 2, trace="mock.json"))
            else:
                result = native_trial(folder, case, arm, grade)
            path = folder / "episode.json"
            write(path, json.dumps(result, ensure_ascii=False))
            rec = result["record"]
            trace = folder / rec["trace"]
            t = read(trace)
            row = dict(
                job,
                config_sha256=config,
                mode=plan["mode"],
                memory_sha256=arm["sha256"],
                started=started,
                ended=time(),
                reward=rec["reward"],
                success=rec["reward"] == 1,
                trace=str(trace.relative_to(out)),
                trace_sha256=sha256(trace.read_bytes()).hexdigest(),
                episode_sha256=sha256(path.read_bytes()).hexdigest(),
                session_id=t.get("session_id"),
                status=rec.get("status"),
                initial_sha256=digest_text(json.dumps(t["initial"], sort_keys=True))
                if "initial" in t
                else None,
                protocol=captured(t, arm["text"])[1] if plan["mode"] == "native" else None,
                missing_response_steps=rec.get("missing_response_steps", []),
                capture_gaps=[
                    i
                    for i, v in enumerate(t.get("turns", []), 1)
                    if not v.get("action") or v.get("capture_error")
                ],
            )
            write(folder / "result.json", json.dumps(row))
        rows.append(inspect(folder, plan, job, config))
        if new:
            print(len(rows), job["trial_id"], rows[-1]["reward"], flush=True)
            write(out / "results.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    write(out / "results.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    print(f"Verified {len(rows)}/60")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "run", "check", "mock"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--root", type=Path, default=BASE / "replay/fixed")
    parser.add_argument(
        "--panel", type=Path, default=Path("/mnt/workspace/amb-judge-pilot-1225c/panel.jsonl")
    )
    parser.add_argument(
        "--offline", action="store_true", help="Skip AgentRL availability check at preflight"
    )
    parser.add_argument("--limit", type=int, default=60, choices=range(1, 61), metavar="N")
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "mock" and not args.out:
        parser.error("Specify a separate --out for mock data")
    if args.offline and args.action != "preflight":
        parser.error("--offline is for preflight only")
    out = (args.out or BASE / "intervention/acl1226-v1").resolve()
    path = out / "plan.json"
    if args.action == "check":
        plan = read(path)
        config = sha256(path.read_bytes()).hexdigest()
        rows = [
            inspect(out / j["trial_id"], plan, j, config)
            for j in plan["jobs"]
            if (out / j["trial_id"] / "result.json").exists()
        ]
        index = list(map(json.loads, (out / "results.jsonl").read_bytes().splitlines()))
        require(
            index == rows and len(rows) == 60, "Incomplete or stale index, resume before analysis"
        )
        print(
            plan["mode"],
            "verified 60/60, traces with gaps",
            sum(bool(r["capture_gaps"] or r["missing_response_steps"]) for r in rows),
        )
        return
    require(not out.is_relative_to(args.root.resolve()), "Keep output outside frozen Replay")
    plan = mock_plan() if args.action == "mock" else setup(args)
    plan.update(seed=1226, jobs=schedule(1226), output=str(out))
    if path.exists():
        require(read(path) == plan, "Source, code or runtime drift; use a fresh output directory")
    else:
        require(args.action != "run", "Run preflight first")
        out.mkdir(parents=True, exist_ok=True)
        require(not any(out.iterdir()), "Use a new output directory")
        write(path, json.dumps(plan, ensure_ascii=False, indent=2))
    if args.action == "preflight":
        print("Frozen", path)
        return
    if args.action == "run":
        import fcntl

        lock = (out / "run.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    context = nullcontext()
    if args.action == "run":
        from scripts.replay import online_judge

        context = online_judge(Path(plan["cases"][MARIA]["questions"]))
    with context as grade:
        execute(out, plan, grade, args.limit)


if __name__ == "__main__":
    main()
