"""One overwrite-only Markdown snapshot per batch. No prompts or vectors in the monitor."""

import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from .evaluation.efficiency import memory_metrics, reported_coverage, token_coverage
from .memories.registry import METHODS
from .services import JUDGE, MEMORY
from .memories.reme.memory import PHASE_FIELDS
from .memories.xskill.memory import METRICS as XSKILL_FIELDS
from .memories.xskill.memory import PHASES, progress_file

INTERVAL = 30
BEIJING = timezone(timedelta(hours=8))
FIELDS = (
    "agent_tokens",
    "memory_llm_tokens",
    "embedding_tokens",
    "rerank_tokens",
    "judge_calls",
    "action_count",
    "actual_writes",
    "retrieved_items",
    "injected_tokens",
    "search_calls",
    "truncated_searches",
    "update_calls",
    "search_elapsed_s",
    "update_excl_snapshot_s",
    "snapshot_elapsed_s",
    "memory_llm_calls",
    "embedding_calls",
    "rerank_calls",
    "elapsed_s",
)


def add_counts(stats, costs, qa, execution, correct, successes, coverage=None):
    if qa or execution:
        if coverage is None:
            coverage = token_coverage([costs.get("agent_tokens")])
        if coverage["agent_tokens_covered"] is None:
            stats["legacy_coverage_unknown"] = 1
        elif coverage["agent_tokens_covered"]:
            stats["covered"] += coverage["agent_tokens_covered"]
            stats["known_tokens"] += coverage["known_agent_tokens"]
    stats.update(qa=int(qa), execution=int(execution), correct=int(correct), successes=int(successes))
    costs = memory_metrics(costs)
    for key in (*FIELDS, *PHASE_FIELDS, *XSKILL_FIELDS):
        if costs.get(key) is None:
            stats["unknown_" + key] = 1
        else:
            stats[key] += costs[key]


def hardware():
    lines = ["## GPU", "", "| GPU | Utilization | VRAM used / total (MiB) |", "|---|---:|---:|"]
    try:
        gpu = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
        )
        for line in gpu.splitlines():
            index, util, used, total = map(str.strip, line.split(","))
            lines.append(f"| {index} | {util}% | {used} / {total} |")
    except (OSError, subprocess.SubprocessError, ValueError):
        lines.append("| Unavailable | — | — |")
    lines.extend(
        ["", "## vLLM", "", "| Engine | Running | Waiting | KV cache |", "|---|---:|---:|---:|"]
    )
    url = os.environ.get("ANTHROPIC_BASE_URL", "http://127.0.0.1:18080").rstrip("/")
    engines = defaultdict(dict)
    try:
        with urlopen(url + "/metrics", timeout=2) as response:
            for line in response:
                match = re.match(
                    r"vllm:(num_requests_running|num_requests_waiting|kv_cache_usage_perc|gpu_cache_usage_perc)(\{.*\})?\s+(\S+)",
                    line.decode(),
                )
                if match:
                    metric, labels, value = match.groups()
                    engine = re.search(r'\bengine(?:_id)?="([^"]+)"', labels or "")
                    engines[engine[1] if engine else "all"][metric] = float(value)
    except (OSError, ValueError):
        engines.clear()
    for engine, metrics in sorted(engines.items()):
        kv = metrics.get("kv_cache_usage_perc", metrics.get("gpu_cache_usage_perc"))
        cache = "—" if kv is None else f"{kv:.1%}"
        lines.append(
            f"| {engine} | {metrics.get('num_requests_running', '—')} | {metrics.get('num_requests_waiting', '—')} | {cache} |"
        )
    if not engines:
        lines.append("| Unavailable | — | — | — |")
    return lines


def ratio(a, b):
    return f"{a / b:.1%}" if b else "—"


def pooled_metrics(groups):
    memory_details = []
    lines = [
        "",
        "### Pooled targets",
        "",
        "| Memory | QA | Execution | CSR | Known agent tokens (targets covered) | Memory LLM | Embedding | Rerank | Judge calls | Steps/exec | Seconds/target |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    memory = [
        "",
        "### Memory",
        "",
        "| Method | Writes | Retrieved/search | Injected tokens/search | Truncated | Search ms | Update ms excl. snapshot | Snapshot ms/update | LLM calls | Embed calls | Rerank calls |",
        "|---|" + "---:|" * 10,
    ]
    for m, s in groups.items():
        n = s["qa"] + s["execution"]

        tokens = "—"
        if n and not s["legacy_coverage_unknown"]:
            subtotal = f"{s['known_tokens']:,}" if s["covered"] else "—"
            tokens = f"{subtotal} ({s['covered']}/{n})"

        def metric(key, divisor=None, scale=1):
            if s["unknown_" + key] or not (n or s["update_calls"]):
                return "—"
            if divisor is None:
                return f"{s[key]:,}"
            return f"{s[key] * scale / divisor:.2f}" if divisor else "—"

        lines.append(
            f"| {m} | {s['correct']}/{s['qa']} | {s['successes']}/{s['execution']} | {ratio(s['correct'] + s['successes'], n)} | {tokens} | {metric('memory_llm_tokens')} | {metric('embedding_tokens')} | {metric('rerank_tokens')} | {metric('judge_calls')} | {metric('action_count', s['execution'])} | {metric('elapsed_s', n)} |"
        )
        searches = s["search_calls"]
        updates = s["update_calls"]
        memory.append(
            f"| {m} | {metric('actual_writes')} | {metric('retrieved_items', searches)} | {metric('injected_tokens', searches)} | {ratio(s['truncated_searches'], searches)} | "
            f"{metric('search_elapsed_s', searches, 1000)} | "
            f"{metric('update_excl_snapshot_s', updates, 1000)} | "
            f"{metric('snapshot_elapsed_s', updates, 1000)} | "
            f"{metric('memory_llm_calls')} | {metric('embedding_calls')} | {metric('rerank_calls')} |"
        )
        if m == "reme":
            memory_details += [
                "",
                "### ReMe",
                "",
                "| Phase | Runs | LLM calls | Tokens | Seconds | Created | Updated |",
                "|---|---:|---:|---:|---:|---:|---:|",
                f"| AutoMemory (daily) | {metric('auto_memory_runs')} | {metric('auto_memory_calls')} | {metric('auto_memory_tokens')} | {metric('auto_memory_elapsed_s', 1)} | {metric('daily_created')} | {metric('daily_updated')} |",
                f"| AutoDream (digest) | {metric('auto_dream_runs')} | {metric('auto_dream_calls')} | {metric('auto_dream_tokens')} | {metric('auto_dream_elapsed_s', 1)} | {metric('digest_created')} | {metric('digest_updated')} |",
            ]
        if m == "xskill":
            memory_details += [
                "",
                "### XSkill",
                "",
                "| Phase | LLM calls | Tokens | Seconds | Forced finals | At output cap | Length finishes |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for phase in PHASES:
                memory_details.append(
                    f"| {phase} | {metric(phase+'_calls')} | {metric(phase+'_tokens')} | "
                    f"{metric(phase+'_elapsed_s', 1)} | {metric(phase+'_forced_finals')} | "
                    f"{metric(phase+'_output_cap')} | {metric(phase+'_length_finishes')} |"
                )
            memory_details += [
                "",
                f"Publications {metric('skills_published')} · available on "
                f"{metric('skill_available_targets')}/{n} targets · invoked on "
                f"{metric('skill_invoked_targets')}/{metric('skill_available_targets')} eligible targets "
                f"· loaded on {metric('skill_loaded_targets')} targets "
                f"· successful body loads {metric('skill_loads')}/{metric('skill_invocations')} calls",
            ]
    return lines + memory + memory_details


class Monitor:
    def __init__(self, root: Path, jobs, args):
        self.path = root / "status.md"
        self.has_protocol = (root / "protocol.json").exists()
        self.args = args
        self.jobs = jobs
        self.stats = {name: Counter() for name in jobs}
        self.finished = set()
        self.live = {}
        self.retries = Counter()
        self.failures = Counter()
        self.reason = ""
        self.device = []
        self.next_refresh = 0
        self.started = time.monotonic()
        self.new_targets = 0
        self.version = "—"
        self.commit = "—"
        if (Path(__file__).parents[1] / ".git").exists():
            try:
                self.commit = subprocess.check_output(
                    ["git", "rev-parse", "--short", "HEAD"],
                    cwd=Path(__file__).parents[1],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=2,
                ).strip()
            except (OSError, subprocess.SubprocessError):
                pass
        self.target_count = 0
        lengths = {}
        for name, (slug, _) in jobs.items():
            if slug not in lengths:
                plan = root / "plans" / slug / "manifest.json"
                lengths[slug] = sum(
                    e["kind"] != "session"
                    for e in json.loads(plan.read_text(encoding="utf-8"))["events"]
                )
            self.target_count += lengths[slug]
            directory = root / "runs" / name
            cost = directory / "cost.json"
            if cost.exists():
                self.finished.add(name)
                report = json.loads(cost.read_text(encoding="utf-8"))
                kinds = report["by_kind"]
                qa = kinds.get("qa", {}).get("count", 0)
                execution = kinds.get("execution", {}).get("count", 0)
                add_counts(
                    self.stats[name],
                    report["total"],
                    qa,
                    execution,
                    report["qa_correct"],
                    report["execution_successes"],
                    coverage=reported_coverage(report, qa + execution),
                )
            elif (directory / "events.jsonl").exists():
                # Provisional until the worker restores the authoritative done checkpoints.
                with (directory / "events.jsonl").open(encoding="utf-8") as records:
                    for line in records:
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            break
                        count_event(self.stats[name], row)

    def update(self, name, done, total, phase, status, failure, counts, version):
        now = time.monotonic()
        start, last, old, *_ = self.live.get(name, (now, now, 0))
        self.live[name] = (start, now if done > old else last, done, total, phase, status)
        if version:
            self.version = version
        if counts is not None:
            if phase == "Saved":
                self.new_targets += sum(
                    counts[k] - self.stats[name][k] for k in ("qa", "execution")
                )
            self.stats[name] = counts
        stage, retry, _ = phase.partition(" retry ")
        if retry and status == "running":
            self.retries[stage] += 1
        if failure:
            self.failures[stage] += 1
            if not self.reason:
                self.reason = f"{name} · {phase} · saved {done}/{total} · {failure}"
        if status == "complete":
            self.finished.add(name)
            del self.live[name]

    def write(self, state):
        now = time.monotonic()
        if now >= self.next_refresh:
            self.device = hardware()
            self.next_refresh = now + INTERVAL
        args = self.args
        stamp = datetime.now(BEIJING)
        elapsed = now - self.started
        speed = self.new_targets * 60 / elapsed if elapsed else 0

        def duration(seconds):
            return str(timedelta(seconds=int(seconds)))

        methods = args.memory
        specs = [METHODS[m] for m in methods]
        groups = {m: Counter() for m in methods}
        cells = defaultdict(list)
        for name, (slug, m) in self.jobs.items():
            groups[m].update(self.stats[name])
            cells[m, slug.split("/")[0]].append(name)
        totals = sum(groups.values(), Counter())
        done = totals["qa"] + totals["execution"]
        size = len(self.jobs)
        complete = len(self.finished)
        active = sum(row[-1] == "running" for row in self.live.values()) if state != "PAUSED" else 0
        paused = len(self.live) - active

        def bar(value, total):
            filled = int(20 * value / total) if total else 0
            return "`" + "█" * filled + "░" * (20 - filled) + "`"

        lines = [
            "# AgentMemoryBench · " + state,
            "",
            f"**{stamp:%Y-%m-%d %H:%M:%S} UTC+8** · refresh every {INTERVAL}s · check timestamp for stale data",
            "",
        ]
        if self.reason:
            lines.extend(["> " + " ".join(self.reason.splitlines()), ""])
        lines.extend(
            [
                f"**Streams** {bar(complete, size)} {complete}/{size} ({ratio(complete, size)}) · running {active} · paused {paused} · pending {size - complete - len(self.live)}",
                "",
                f"**Targets** {bar(done, self.target_count)} {done}/{self.target_count} ({ratio(done, self.target_count)}) · QA {totals['qa']} · execution {totals['execution']}",
                "",
                f"This launch · elapsed {duration(elapsed)} · {speed:.2f} targets/min",
            ]
        )
        if state == "RUNNING" and speed and not args.resume:
            left = (self.target_count - done) * 60 / speed
            lines.append(
                f" · ETA {duration(left)} · finish ~{stamp + timedelta(seconds=left):%m-%d %H:%M} UTC+8"
            )
        lines.extend(
            [
                "",
                "## Streams",
                "",
                "| Stream | Events | Stage | Elapsed | Since last save |",
                "|---|---:|---|---:|---:|",
            ]
        )
        for name, (start, last, n, total, phase, status) in self.live.items():
            if name.startswith("xskill/") and "write" in phase and status == "running":
                live = progress_file(self.path.parent / "runs" / name)
                try:
                    row = json.loads(live.read_text(encoding="utf8").splitlines()[-1])
                    if row["event"] == f"traj_{n:06d}":
                        phase += f" · {row['stage']} {row['progress']} · {row['call']} calls"
                except (OSError, IndexError, json.JSONDecodeError):
                    pass  # First request in flight, or the child just closed the log.
            lines.append(
                f"| {name} | {n}/{total} | {phase} | {duration(now - start)} | {duration(now - last)} |"
            )
        lines.extend(
            [
                "",
                "## Configuration",
                "",
                f"{args.suite} · Online / Fixed · {args.model} · Claude Code {self.version} · git {self.commit}",
                "",
                f"Seeds {', '.join(map(str, args.seeds))} · streams {args.jobs} · judge slots {args.judge_jobs}"
                + (f" · memory LLM slots {args.memory_jobs}" if any(m.role for m in specs) else "")
                + f" · retries {args.retries}",
                "",
                f"Judge {JUDGE.get('model', 'Qwen/Qwen3-14B')}"
                + (
                    f" | Memory LLM {MEMORY['model']}"
                    if MEMORY and any(m.role for m in specs)
                    else ""
                )
                + (
                    f" · BGE-M3 ({args.embedding_backend})"
                    if any(m.access == "retrieval" for m in specs)
                    else ""
                )
                + (
                    f" · memory cap {args.memory_tokens:,} tokens"
                    if any(m.uses_budget for m in specs)
                    else ""
                ),
                "",
                *(
                    ["Agent and Docker configuration in `protocol.json`", ""]
                    if self.has_protocol
                    else []
                ),
                "## Preliminary results",
                "",
                "Each cell averages seeds within history, then histories equally. ∗ marks incomplete cells. Compare matched runs after completion.",
            ]
        )
        domains = list(dict.fromkeys(d for _, d in cells))
        for title, num, den in [
            ("QA accuracy", "correct", "qa"),
            ("Execution success", "successes", "execution"),
        ]:
            lines.extend(
                [
                    "",
                    "### " + title,
                    "",
                    "| Memory | " + " | ".join(domains) + " |",
                    "|---|" + "---:|" * len(domains),
                ]
            )
            for m in methods:
                values = []
                for d in domains:
                    names = cells[m, d]
                    histories = defaultdict(list)
                    for name in names:
                        s = self.stats[name]
                        if s[den]:
                            histories[name.split("/")[-1]].append(s[num] / s[den])
                    value = f"{mean(map(mean, histories.values())):.1%}" if histories else "—"
                    values.append(
                        value + ("∗" if histories and not self.finished.issuperset(names) else "")
                    )
                lines.append(f"| {m} | " + " | ".join(values) + " |")
        lines.extend(
            pooled_metrics(groups)
            + [""]
            + self.device
            + [
                "",
                "## Retries this launch",
                "",
                "| Stage | Retries scheduled | Failures |",
                "|---|---:|---:|",
            ]
        )
        for stage in sorted(self.retries.keys() | self.failures.keys()):
            lines.append(f"| {stage} | {self.retries[stage]} | {self.failures[stage]} |")
        if not self.retries and not self.failures:
            lines.append("| — | 0 | 0 |")
        if state in ("PAUSING", "PAUSED"):
            lines.extend(
                [
                    "",
                    "## Resume after exit",
                    "",
                    "~~~bash",
                    "cd " + shlex.quote(str(Path(__file__).resolve().parents[1])),
                    *(
                        [os.environ["AMB_RESUME_COMMAND"]]
                        if "AMB_RESUME_COMMAND" in os.environ
                        else [
                            "source "
                            + next((m.venv for m in specs if m.venv != ".venv"), ".venv")
                            + "/bin/activate",
                            *(line for spec in specs for line in spec.resume_env),
                            'export PATH="$PWD/.venv/node_modules/.bin:$PATH"',
                            "export ANTHROPIC_BASE_URL=http://127.0.0.1:18080 ANTHROPIC_API_KEY=local",
                            "python -u -m agentmemorybench.batch " + shlex.join(sys.argv[1:]),
                        ]
                    ),
                    "~~~",
                ]
            )
        try:
            self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError as error:
            print(f"Status update failed: {error}", file=sys.stderr)


def count_event(stats, row):
    qa = row["kind"] == "qa"
    execution = row["kind"] == "execution"
    success = row.get("reward") == 1
    add_counts(stats, row["cost"], qa, execution, qa and success, execution and success)
