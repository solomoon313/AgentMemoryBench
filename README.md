# AgentMemoryBench

AgentMemoryBench studies how agents retain and use facts about a user and experience from earlier actions across a sequence of tasks.

This branch starts a new implementation. It reuses the Docker environments from the [previous code release](https://github.com/solomoon313/AgentMemoryBench/tree/9dfda8dede15bf16518524e4614ed89344795413). The new runner is under development.

## Replay flip audit

Run `python scripts/replay_flip_audit.py --root /path/to/replay/fixed --out /new/report/dir` on the machine hosting both Replay and its original online traces. Use a fresh directory. Add `--quick` to read only the completed reports. No model or controller is called. The default panel uses histories 2 and 6 and three seeds. Missing reports appear in skipped.csv.

Each target contributes First to its earliest available snapshot, then successive snapshot pairs. Success requires reward exactly 1. Keep partial rewards in the flip list. The pooled flip rate divides FS plus SF by all adjacent pairs. Helpful, Harmful and Related denominators count prior failures, prior successes and flips respectively. Attribution still requires judging. Inspect the environment and interval CSVs before sampling.

Candidate status means the saved trace and evidence structure passed preliminary checks. It does not guarantee causality or a valid verdict. Review gaps, Skill exposures and unexpected question changes separately. Budget-only WebShop changes remain flagged for price review. The pilot timing estimate uses three QA and five execution runs, with ideal parallel scaling for the requested job count. It excludes interventions and retries.

## Transfer and Oracle QA

See [Transfer setup](TRANSFER.md) for data requirements, native checks and matched comparisons. The [E9.4 queue guide](E94.md) covers per-environment scheduling, resuming and QA-only controls. See [reproduction notes](reproduction/README.md) before comparing runs from different deployments.

## Configured runs

Use Python 3.11 for the base environment. Run from the checkout root.

```bash
bash scripts/setup.sh base
bash scripts/setup.sh mem0
bash scripts/run.sh check --memory mem0
bash scripts/run.sh smoke --config configs/qwen38-27b.toml --memory mem0 --jobs 1
bash scripts/run.sh stage1 --memory mem0 --jobs 2 --judge-jobs 2 --memory-jobs 2
```

- [Backbone](configs/qwen38-27b.toml) selects the Anthropic-compatible agent, tokenizer and output root. Set `AMB_OUTPUT_ROOT` to reuse an existing experiment tree.
- [Services](configs/services.toml) selects OpenAI-compatible memory and judge servers plus local embedding and reranking. Use `--services configs/local.toml` for a private copy. Override URLs with `AMB_MEMORY_URL`, `AMB_JUDGE_URL`, `AMB_EMBEDDING_URL` and `AMB_RERANKER_URL`. LLM URLs include `/v1`.
- Set `AMB_MEMORY_API_KEY` and `AMB_JUDGE_API_KEY` separately. vLLM defaults to a local placeholder. To use SiliconFlow set the corresponding provider to `siliconflow`, URL to `https://api.siliconflow.cn/v1` and select a supported model. Unset any conflicting URL override. Missing cloud credentials prompt at startup. Never put keys in TOML.
- Choose one method per launch. For B3-B8, Stage 1 and 2 reuse `<root>/b012/<suite>` or explicit `--plans-from`. Use a new output directory for changed model settings. Repeat the command to resume. Limits apply per batch. Checks and runs can incur API charges.
- Use `scripts/run.sh` for configured runs. Direct Python entry points retain the historical defaults. Stored B012 results remain in their existing directories.

### Audit historical judge labels

Set `AMB_JUDGE_URL` and `AMB_JUDGE_API_KEY` for the vLLM judge. Use a new output directory.

```bash
.venv/bin/python -m scripts.audit_judge /path/to/b012 --output outputs/judge-audit
```

The default seed is 42. Each stage contributes 100 sampled (stream, QA ID) pairs
shared across the three methods. The audit saves paired labels in `labels.jsonl`
and per-group metrics in `summary.json`. The LLM subset includes only predictions
that triggered a new judge request. This checks label agreement on fixed answers.
It cannot reconstruct how changed feedback would have affected later predictions.

## Evaluation design

- **Mixed Stream** interleaves dialogue and interactive tasks that share a memory state.
- **Mixed Task** tests whether a single decision depends on both user history and earlier action outcomes.

The planned evaluation modes are Offline and Online, with Replay, Transfer and Repair as variants of Online.

## Check the Docker environments

Use Python 3.10 or newer in the repository root. The environment client runs with the standard library. Start the Docker services separately and check that the AgentRL controller is reachable at `http://127.0.0.1:5038/api`, or pass `--url` to the command below.

```bash
python -m agentmemorybench.environments.smoke db
```

The command uses fixed actions without an LLM. Each probe runs sample 0 from the [original worker release](https://github.com/solomoon313/AgentMemoryBench/tree/9dfda8dede15bf16518524e4614ed89344795413). It checks that the session disappears from the controller and writes a JSON trace to `outputs/smoke/`. Use `--output DIR` for persistent storage. Keep these reference actions and traces separate from benchmark memory.

| Argument | What a passing check verifies |
| --- | --- |
| `db` | The SQL result supplies the submitted answer and the worker awards 1. |
| `os` | A shell command returns a marker and the worker grades a submission. A reward of 0 is expected for a placeholder. |
| `alfworld` | The first available action produces another observation, then the client cancels. |
| `webshop` | A search produces an observation with available actions, then the client cancels. |
| `kg` | A reference query path and a text answer earn 1. Requires a loaded Freebase database. |
| `all` | All five checks run sequentially and stop at the first failure. |

## Run one episode through Claude Code

The runner starts one `claude -p` process per sample. A temporary loopback MCP server exposes the tools and input schemas returned by that sample's worker. The worker supplies the task, processes actions and assigns the reward.

| `--task` | How an episode ends |
| --- | --- |
| `db` (default) | The agent calls `commit_final_answer`. |
| `os` | The agent calls `answer_action` or `finish_action`. Check the trace for missing output from fast shell commands on the legacy TTY worker. |
| `alfworld` | The agent chooses actions with `take_action` until the worker terminates. |
| `webshop` | The agent searches and clicks until the worker terminates. |
| `kg` | The runner includes the worker's worked example as reference JSON before the question and forwards the CLI's final text (e.g. `Final Answer: #3`) for grading. Requires Freebase. |

From the repository root, install the optional dependencies in a fresh environment. The integration check was tested with Claude Code 2.1.143. If needed, install the CLI locally with `npm install --prefix .venv @anthropic-ai/claude-code@2.1.143` and pass `--claude "$PWD/.venv/node_modules/.bin/claude"` to either command below.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[claude]"
claude --version
```

### Check the CLI and MCP without a model

Start the DB worker first. The following check runs the real CLI against a scripted local Messages API. It requires no model credentials. It verifies the tool inventory, reads the query result, submits the observed value, checks for reward 1 and checks session release.

```bash
python -m scripts.check_claude --output /mnt/data/AgentMemoryBench/outputs/check-claude
```

The check uses a fixed query for sample 0 and synthetic usage counts. Exclude its traces from benchmark scores, token statistics and memory.

### Run a model

Configure `ANTHROPIC_BASE_URL` with the gateway root and `ANTHROPIC_API_KEY` with the gateway credential in the shell. The gateway must serve streaming [Anthropic Messages](https://code.claude.com/docs/en/llm-gateway) with tool use. Set `MODEL_ID` to the exact served model name. An endpoint that only accepts OpenAI Chat Completions requires an adapter.

```bash
python -m agentmemorybench.agents.claude_code --task db --model "$MODEL_ID" --index 0 --effort medium \
    --output /mnt/data/AgentMemoryBench/outputs/claude
```

The runner explicitly sets Claude Code's reasoning effort to `medium` by default and records the requested value in the trace. The Qwen3.8-27B template tested on DSW accepts `low`, `medium` and `xhigh`. It rejects the CLI's implicit `high` with HTTP 400. Keep effort fixed across comparison runs.

Each run uses a fresh workspace and CLI config directory. The [CLI options](https://code.claude.com/docs/en/cli-reference) disable session persistence and restrict MCP to the episode server. Ordinary methods use bare mode with no built-in tools. Native skill methods enable the built-in Skill tool and project skill discovery.

LoCoMo QA and all five execution domains omit `--max-turns`.
The CLI timeout defaults to 600 seconds (`--timeout`).
Each execution worker enforces its own step limit.
Each environment tool call sends one `/interact` request. KG also submits
the final text as a step if its worker is still open. Once the worker returns
`finish: true`, any subsequent tool call is rejected locally before it can
reach the worker or increment the step count. Claude Code can still produce
a closing message. A CLI error or timeout during that wrap-up is logged in
`cli` and leaves the terminal worker score intact.

The JSON trace includes the initial task, actions, worker responses, native score, elapsed time, CLI version, reported model, tools and usage when available. Terminal grading data stays on the evaluator side. Keep raw traces out of agent memory.

Read both `status` and `reward`. A completed submission can earn 0. A task
limit, invalid action or failed agent validation is recorded as a model
outcome. When the CLI ends normally while the worker is still running, the
runner records `agent stopped early` with reward 0 and releases the session.
KG gets its usual final text submission first. Infrastructure errors still
raise exceptions. Start fresh streams for comparisons with this scoring rule.
Older runs could retry early exits and thereby change later memory.

## Run an online mixed stream

On DSW, with the five workers, Python environment, local Qwen gateway on port
18080 and judge setup ready, run this from the repository root.

```bash
bash scripts/check_stream.sh --judge
```

This runs the first two LoCoMo-6 QA and DB pairs for seed 1 with `--memory none`.
The agent has no access to past dialogue, so this check can produce low QA scores.
It stores the plan and run under `outputs/check-stream`.
With `--judge`, the runner reads `SILICONFLOW_API_KEY` once before the first
event or prompts for it without echo. It grades each QA immediately after the
agent answers and waits for the score before running the next event. Omit
`--judge` for local inference only. Ungraded QA have no reward.
The smoke run checks the integration and does not enter the paper results.

### Run resumable B0 batches on DSW

Start with a small parallel check. The other two commands only freeze schedules.

```bash
bash scripts/run.sh smoke --memory none --jobs 2
bash scripts/run.sh stage1 --memory none --plan-only
bash scripts/run.sh stage2 --memory none --plan-only
```

| Suite | Histories and tasks | Default seeds | Streams | QA + execution targets |
| --- | --- | --- | ---: | ---: |
| `smoke` | First two pairs of history 6 for each of DB and OS | 1 | 2 | 4 + 4 |
| `stage1` | Histories 6 and 2 paired separately with each of five domains | 1, 2, 3 | 30 | 2,985 + 2,985 |
| `stage2` | Histories 0–9, each with five domains mixed using balanced-5 | 1, 2, 3 | 30 | 2,565 + 2,565 |

For the E4-A controls, run `bash scripts/run.sh single --memory mem0` or
`bash scripts/run.sh single --memory awm`. Add `--plan-only` to prepare without inference.
The source defaults to the method's frozen Stage 1 directory. Use `--plans-from`
to specify it explicitly. Each method starts fresh under `single/`. The 30
execution streams retain each original domain, seed and history's task IDs
and order, including overlaps between streams. The six dialogue streams
retain sessions and QA once per history and seed. `source_positions` maps
each event to its mixed position. Compare the same targets within each
condition. The pooled score mixes unequal QA and execution counts.

The two stages use separate output directories. Stage 2 draws independently
for each history. Earlier `controlled` and `ms-all` suites remain available
for reproducing previous runs, with their original sampling rules.

Remove `--plan-only` to run a frozen suite with Qwen3.8-27B at medium effort.
Each QA is graded immediately. Cloud judging can incur charges. Up to

`--jobs` streams (default 2) run in separate processes. Each follows its own
event order. To test a subset, use e.g. `--seeds 1 --output /mnt/data/AgentMemoryBench/outputs/subset`.

Use `--jobs 6 --judge-jobs 2` to run six streams with at most two simultaneous
online judge requests across this batch. Each reference answer uses a slot
only during the request. Local exact matches, agent calls and embeddings
consume no judge slots. The default is two. Both limits can change on resume.
Separate launchers have independent limits. This setting does not cap RPM or TPM.

The default root for B0 is `outputs/qwen38-27b/online/fixed/baselines/none/<suite>/`.
Keep `batch.json`, `plans/`, `methods.json` and `protocol.json` together. The first launch
with scheduled work records the access mode and method settings, including
the retrieval tokenizer SHA-256, in `methods.json`. Planning alone does not
require a tokenizer. For a batch created before this file existed, the
launcher checks the method settings in existing stream manifests, including
completed streams, before creating the file. If they differ, restore the
original configuration or use a new output root. Rerun the same command to continue.
If the agent tokenizer moves, update the tokenizer path in the backbone config. Runs
with a frozen tokenizer SHA-256 accept identical content at a new location
and keep the original manifest intact. Older runs without a hash retain
the path check.

The first scheduled launch freezes the Claude Code version, QA turn policy,
worker-controlled execution budget, built-in Skill access, prompt builder hash
and running local Compose image tags and IDs in `protocol.json`. Unavailable
probes are recorded as null. A change in any field stops resume before dispatch.
If streams predate the file, `previous_runs_unverified` marks those earlier
launches as unverified. Planning alone does not bind the runtime.

For new matched batches, `--plans-from` records the source directory in
`batch.json`. Copying plans checks the suite, seeds and shared settings
(model, effort, judge model and memory budget where present). Keep the
source available through the first scheduled launch, even after `--plan-only`.
That launch checks the source Claude version, turn policy, execution budget,
prompt hash and Docker images before dispatch. Skill access remains specific
to each method. Missing source evidence appears in `source_unverified` in
`protocol.json`. Subsequent launches use the local frozen protocol.

You can change the job count. Choose a fresh `--output` for different seeds,
data, model settings or a new experiment. Run one launcher per output suite.

Interactive terminals show a batch counter and one progress bar per active
slot. The counters include dialogue sessions. A step advances after its
checkpoint is saved. Use `--plain` for line-based output, also selected when
stdout is redirected. Each attempt to run a stream has a separate
`runs/<stream>/run-*.log`. Existing environments need `python -m pip install 'rich>=13'`.

Open `<output>/<suite>/status.md` for the latest snapshot. The parent overwrites
it every 30 seconds during execution and on pause or completion. Reload the
file if the editor caches it. Check the UTC+8 timestamp after a lost session.
The page shows committed targets, live stages, per-method costs, retries,
GPU utilization and memory, and vLLM running/waiting requests and KV cache.
Unavailable hardware metrics are optional. ETA uses targets saved during this
launch. Hardware and retry counts also describe this launch.

The QA and execution tables average seeds within each history and give histories
equal weight. Incomplete cells (∗) use only observations available so far.
Pooled CSR counts successful QA and execution targets together. Sessions
contribute to cost and event counts only. Keep the original output directory
when using the resume command printed in a paused snapshot.

The runner retries failed stages up to five times after the first attempt,
waiting 1, 2, 4, 8 and 16 seconds. Use `--retries 0` for one attempt.
The budget resets for each stage and on manual resume. A stage can include
several HTTP requests, such as grading multiple references, embedding a
batch of chunks or executing a multi-turn episode. A zero reward completes
the event normally. When any stage exhausts its retries, the whole batch
pauses. Invalid settings, missing files and invalid checkpoints stop the
batch without retrying. Only completed runs advance the overall counter.

An authentication or balance error from the shared judge pauses
the entire batch immediately, without spending the five retries. The scheduler
stops launching streams and interrupts retry waits. Active streams can finish
their current episode or memory write. QA predictions are saved before grading.
Already-issued requests can still finish. The launcher reports the first
failure, stream, stage and saved progress, then exits nonzero after workers
stop. A generic 400 or 403, rate limit or network failure uses the normal
per-stage retry budget. If judge credentials need replacing, run
`unset AMB_JUDGE_API_KEY` and repeat the command with the same output directory. The pause only

applies to this invocation.

Repeat the command to continue all unfinished streams. To resume just one,
append the printed `--resume` option to the original command. For example,

```bash
bash scripts/run.sh smoke --memory streamicl --resume streamicl/db/seed-1/locomo-6
bash scripts/run.sh smoke --memory none --resume db/seed-1/locomo-6
```

Keep the stream's `checkpoints/` directory. Completed events (including zero
rewards) restore in order. StreamICL and Chunk-level RAG restore stored text,
vectors, positions and chunk IDs from each `*.done.json`. A saved
`*.answer.json` resumes at grading. A scored retrieval event with
`*.ready.json` resumes at memory update. If the first unfinished event already
has one matching, successfully returned terminal worker trace, resume reuses
its reward and CLI usage. A clean CLI exit recorded as `agent stopped early`
also retains its zero reward, including when no tools were called. Conflicting
terminal records stop recovery. For older traces it reconstructs retrieval metadata from the prior
index, marks `restored_terminal_trace`, and leaves original search latency
unknown. Unanswered calls stay in the trace and count as attempts. Their
one-based positions appear in `missing_response_steps` and they are excluded
from memory. An unfinished Docker episode starts again from its original
sample ID in a fresh session. The next event waits
until the current one completes.

### E8 memory snapshots

Both stages automatically retain five points in each resumable stream's
`snapshots/manifest.json`. The cutoff at fraction f is the event that
commits target ceil(f × N), counting QA and execution only. Session updates
are included in the prefix. The 100% point also includes trailing sessions.
Short smoke runs can have multiple percentages at the same event.

No Memory records just the cutoff. StreamICL, Chunk-RAG and AWM reference
the ordered checkpoint prefix (including pending AWM candidates). ACE
references the corresponding playbook. Mem0, EverOS, XSkill and ReMe copy
the matching rolling archive into `snapshots/020/state.zip` through
`snapshots/100/state.zip`. Keep the original manifest and referenced files.
Resume checks committed boundaries before continuing. An overwritten slot
cannot substitute for a missing historical archive.

For an existing B012 suite, run these commands after the launcher exits.
The first fills missing points for complete rows in `summary.csv`. The
second checks counts and state hashes without writing. Both also accept
one completed run directory. Neither command calls a model or reruns tasks.

```bash
base=/mnt/data/AgentMemoryBench/outputs/qwen38-27b/online/fixed/b012
python -m scripts.snapshots "$base/stage1" --backfill
python -m scripts.snapshots "$base/stage1"
```

Use `stage2` for the other suite. For each fully completed B012 stage
expect 90 streams and 450 points. For old data the first backfill records
the state available today. Its checksum cannot verify earlier provenance.

The Python context manager `agentmemorybench.snapshots.snapshot_view(ctx, 40)`
opens a disposable view at 40% using the stream's method dependencies.
It yields a search callable bound to that cutoff, or the published skill
directory for XSkill. Use a fresh view per replay target. The view exposes
no update hook. Replay sampling and scoring are separate from snapshot capture.

### RecentContext-16K

Use `--memory recent-context` with the default 16,384-token budget. The
method stores every visible session, QA and execution, including failures,
using the same 512-token chunks and feedback labels as Chunk-level RAG.
It takes the chronological suffix, counting separators and labels against
the budget. The oldest visible chunk can start mid-text. It ignores the
query and makes no embedding, reranker or memory LLM requests. QA still
uses the normal judge. B2 selects up to eight chunks, so the two methods
can inject different amounts of text.

Use a separate destination and a frozen source of the desired size. For the
paired six-stream run, use the existing Mem0 Stage 2 plans (histories 2 and
6, three seeds). This copies task manifests and references only. Start with
`--plan-only`, verify six streams, then repeat without that flag to run.

```bash
base=/mnt/data/AgentMemoryBench/outputs/qwen38-27b
src="$base/online/fixed/memory-Qwen3.5-9B/mem0/stage2"
dest="$base/online/fixed/baselines/recent-context"
bash scripts/run.sh stage2 --memory recent-context --plans-from "$src" --output "$dest" --plan-only
# After the source run finishes, verify the five frozen points per stream.
python -m scripts.snapshots "$dest/stage2"
bash scripts/run.sh replay --memory recent-context --source "$dest/stage2" --output "$base/replay/fixed/baselines" --full --plan-only
```

Stage 1 and Single use the same method name. For Single, point
`--plans-from` at a frozen Stage 1 suite. Repeat the original command to
resume. Replay restores the prefix at each snapshot, including events after
the original target. Candidate logs contain only the tail window considered
for packing. `recent_offset_chars` records the dropped prefix within that
window when clipped. Read positions identify the chunks actually injected.

### E8 read-only replay

After snapshot verification, point the launcher at a completed online suite.
Use the same services and credentials as Online. Example for B2:

```bash
src=/mnt/data/AgentMemoryBench/outputs/qwen38-27b/online/fixed/b012/stage2
out=/mnt/data/AgentMemoryBench/outputs/qwen38-27b/replay/fixed
bash scripts/run.sh replay --memory chunk-rag --source "$src" --output "$out" --full --plan-only
# Remove --plan-only to run. For a pilot add --stream balanced-5/seed-1/locomo-6.
```

Only histories 2 and 6 are selected. Use `--full` for every scored target
at every eligible checkpoint. This is 584 + 614 probes per seed in Stage 2.
Without this flag each fifth supplies five QA and five
execution probes by default (`--per-kind`). Selection uses the plan, history
and seed, never scores or method identity. Execution sampling favors domain
coverage within a segment and then underrepresented domains. Compare the
target lists and original plans across methods. Use a different output root for
each model, protocol or sample size. Planning checks metadata and records
the panel without running models. Execution reopens an isolated snapshot
for each probe and starts a fresh episode. Repeating the command skips
completed probes. Incomplete attempts can be repeated.

Start with two files under `OUTPUT/STAGE/METHOD`. A single-stream pilot
places its reports under the selected stream. Reuse the original arguments
with `--report-only` to rebuild them from complete records without running
the agent, controller or judge. Missing probes stop reporting.

- `summary.json` contains the three metrics and BWT at gaps 1 to 4, averaged
  over streams within each seed, then reported with mean, sample SD and
  variance across seeds. Single-seed dispersion is null. The paired section
  breaks down online, first and final scores by QA, execution and execution
  environment. Gains use the same targets at all three points, including the
  last segment. The later gain therefore has different weights from BWT.
  Percentile 95% intervals for these gains jointly resample all occurrences
  of a target ID (2,000 draws, seed 42) with fixed observation weights.
  They describe task variation conditional on the observed stream histories,
  not uncertainty across new users. A single unique target has no interval.
- `cases.jsonl` has one row per original target per stream. Join by stream,
  source_position and target_id within a suite. Resolve online paths from
  `source_runs/stream` and replay paths from `replay_root/stream` using the
  roots in the summary. Each replay entry links a trace and a result with
  retrieval candidates, budget metadata and judge output. Skill calls use
  the native trace. Keep traces, candidates and reference answers private.

Each stream retains `plan.json`, `metrics.json` and the original numbered
checkpoint directories. Matrices use source segment then evaluation round.
Replay SR weights all final targets equally within each stream and kind.
BWT averages final minus first post-segment score over segments 1 to 4.
Forgetting averages peak (including final) minus final over those segments.
Gap d compares each segment's first observation with its observation d rounds
later, averaging over the 5-d eligible segments. All scores are fractions.

For a matched sensitivity check, add `--frozen-null` to repeat each segment
at its own first post-segment snapshot for every eligible round. Results go
under `OUTPUT/frozen-null/`. The folder and evaluation_round identify the
round, while snapshot identifies the actual memory cutoff. Compare matched
panels with the same number of repeats. This measures apparent drift under
fixed memory, including agent, retrieval, environment and judge variability.

`python -m scripts.audit_b0_retest "$base"` reads existing B012 outcomes.
It pairs each Stage 2 execution with its Stage 1 domain at the same position.
QA uses the DB stream as a fixed reference. Inspect protocol differences and
confirm runs were independent before interpreting disagreement. Two-run
disagreement does not estimate five-round peak selection bias.

### Batch results

At batch end, `summary.csv` lists one row per stream. Only streams with
`cost.json` contribute measurements. Incomplete rows have blank metrics.
Resumed totals cover completed events and any reused answer, excluding
downtime and discarded attempts. For one standalone B0 stream, pass
`--resume-dir PATH` to `agentmemorybench.runner` to enable the same checkpoints.

### Compare StreamICL and Chunk-level RAG

With the Qwen service running, start one local [BGE-M3](https://huggingface.co/BAAI/bge-m3)
process for all streams. It loads the dense encoder directly with Transformers
in the existing `/opt/llm-serving/qwen38-cu129` Python environment. First launch
downloads the model files from ModelScope, checks their SHA-256 hashes and
caches them in `/mnt/data/models/bge-m3`. Later launches reuse the cache.

```bash
bash scripts/bge_m3.sh serve cuda:0
```

Keep that terminal open. Use `cuda:1` or `cpu` to change the device. In a
second terminal, check the service and launch the benchmark from the checkout.
Fresh installs via `scripts/setup_base.sh` already include the client dependencies.

```bash
bash scripts/bge_m3.sh check
source .venv/bin/activate
python -m pip install -e '.[retrieval]' -i https://mirrors.aliyun.com/pypi/simple/
bash scripts/run.sh smoke --memory streamicl --jobs 2
bash scripts/run.sh smoke --memory chunk-rag --jobs 2 --plans-from outputs/qwen38-27b/online/fixed/baselines/streamicl/smoke
```

The default endpoint is `http://127.0.0.1:18081/v1/embeddings`. It returns
normalized CLS vectors and counts unpadded BGE tokens. Each input must fit
8192 BGE tokens. Set `--plans-from` to reuse the same questions, order and execution IDs.
Use `--plan-only` to freeze the schedule before starting a run.

The smoke suite runs each method on DB and OS, with two QA and two execution
targets per stream. Use `stage1` or `stage2` in place of `smoke` for the full suites.

| Method | Embedding key | Retrieved text |
| --- | --- | --- |
| B1 `streamicl` | Whole dated session, original question or worker request | Session, QA with prediction or full visible episode |
| B2 `chunk-rag` | One raw passage | The same passage, split within an event at 512 agent tokens with no overlap |

We adapt [Self-StreamICL](https://arxiv.org/pdf/2406.08747) to the mixed
stream. StreamICL stores all dialogue sessions and only QA and execution
examples with visible feedback equal to 1. It retrieves up to four examples.
Chunk-level RAG stores every event and retrieves up to eight chunks. Each item
has a task and event label and any visible numeric feedback. The labels are
added after embedding. Neither method summarizes history with an LLM or
indexes reference answers, private judge output or hidden worker results.

Each query searches **all** earlier domains by cosine similarity. The runner
keeps the highest-ranked prefix of whole items that fits `--memory-tokens`
(default 16384 agent tokens), including labels and separators. It cuts an
item only when the first result alone exceeds the cap. The comparison varies
the embedding key, retrieval unit, write policy and number of matches.

Look inside the method and suite directory.
`summary.csv` includes retrieved and injected lengths, embedding tokens,
index writes and the fraction of searches where the cap removed content.
In `runs/<method>/<domain>/seed-N/locomo-N/events.jsonl`, each retrieval
reports the source positions, similarity, zero-based chunk index (null for
whole events) and truncation. Multiple chunks can share a source position.
Each completed event checkpoints its new entries and vectors. Repeating the
command restores them without re-embedding old events. If an update fails
after scoring, the saved outcome is reused for that update.

### B3 personal memory with Mem0 OSS

Start BGE-M3 and the reranker. The check uses a synthetic dialogue and reopens the saved store.

```bash
bash scripts/setup.sh mem0
bash scripts/bge_reranker.sh serve cuda:1  # separate terminal
bash scripts/run.sh check --memory mem0
bash scripts/run.sh smoke --memory mem0 --jobs 1
```

- Each stream has its own Qdrant Local and SQLite history. The observer
  receives dated sessions, QA predictions and execution trajectories,
  including visible feedback on failures. No reference answers are added.
  Each LoCoMo session is one add request with named turns in source order.
  Speaker A uses the user role and speaker B uses the assistant role. The
  adapter sets the extraction observation date from the conversation, stores
  it as session metadata and includes it in the ranked text before token
  budgeting. Existing flat-session checkpoints are incompatible.
  Mem0 decides whether to extract facts. A valid empty list records no writes.
- Mem0 2.2.1 uses its native additive extraction prompt with the memory model
  at temperature 0 and thinking disabled. The base install omits optional
  spaCy and fastembed features. It uses 1024-dimensional BGE-M3 vectors.
  Long lookup inputs keep up to 8190 BGE content tokens in the DSW launcher.
- Search requests up to 30 candidates at threshold 0. BGE-reranker-v2-m3
  scores each pair using at most 1024 tokens on port 18082. The shared
  16,384-token budget applies to the ranked text supplied to Claude.
  Reranking failures propagate to the runner. Rerank tokens are reported
  separately from embedding and generative tokens.
- Judge and Mem0 extraction have independent per-batch limits. In the example,
  up to three judge requests can run alongside two memory LLM requests.
  `--memory-jobs` defaults to 2 and can change on resume. Local embedding
  and reranking consume neither slot. Separate batches do not coordinate limits.
  A rejected key, exhausted balance or exhausted retries pause the batch.
  Repeat the same command to resume. Two alternating ZIP snapshots in
  each run's `memory/` preserve the state matching the last done checkpoint.
  An interrupted write can repeat extraction. An already saved prediction
  and grade are reused. Cost files cover recorded events, not provider billing
  for requests discarded at a restart.

### B4 personal memory with EverOS OSS

Use the existing Claude CLI, LoCoMo-Refined checkout, Qwen agent, BGE-M3
and BGE reranker. EverOS requires Python 3.12 or newer. Setup uses uv
and a dedicated Python 3.13 environment. The BGE server must accept
OpenAI base64 requests. If an older server is running, replace its
serve_bge.py with the current script and restart it between experiments.

```bash
bash scripts/setup.sh everos
bash scripts/run.sh check --memory everos
bash scripts/run.sh smoke --memory everos --jobs 1 --judge-jobs 1 --memory-jobs 1
```

The check writes two synthetic events and reopens their database. All LLM roles, including Profile, use the memory service.

Each stream embeds EverOS 1.8.0 in chat mode with a private local root.
For Episode profile updates rejected for an extra model-supplied
`observed_at` on an explicit item, the adapter removes that field and runs
the original validator again. EverOS retains control of timestamps during
merge. Successful repairs are counted in the stream log.

For local vLLM Atomic Facts only, the first request retains the original
decoding settings. After an SDK timeout, or a truncated or invalid reply
with a 32-character substring repeated at least 32 times (overlaps counted),
existing retries for this event use a repetition penalty of 1.05 until
validation succeeds. A new event or process starts without that penalty.
The repetition threshold is a diagnostic heuristic. There is no new output
cap, extra retry budget, or change to the schema. Event costs and summary.csv
report `everos_atomic_timeout_count`, `everos_atomic_fallback_calls` and
`everos_atomic_fallback_tokens` for instrumented, committed updates.
Timeouts have no returned token usage. Fallback tokens are already included
in memory LLM totals. Record the deployment point when resuming older runs.

LoCoMo participants retain their names and distinct user IDs. QA and
execution history including visible feedback belongs to observer. Session
times are interpreted as UTC, turns advance by milliseconds and later
events by seconds. Synchronous add and flush are followed by background
extraction and index draining. Writes count MemCells, not owner copies.
Two alternating snapshots live under each run's memory directory.

Every logical search queries all three owners with hybrid top-10 and
profiles enabled. Identical episode texts within a session are deduplicated
before global BGE reranking. Nonempty profiles and up to ten episodes
share the same 16,384-token injection cap. The built-in agent track and
provider reranker are disabled. Measured hook usage excludes startup probes.

Use `stage1` or `stage2` in place of `smoke` to reuse the corresponding B012 plans.

### B5 online Agent Workflow Memory

Use the base environment and local BGE-M3. The check induces one workflow from five synthetic SQL trajectories. Smoke checks the cold start.

```bash
bash scripts/run.sh check --memory awm
bash scripts/run.sh smoke --memory awm --jobs 1 --judge-jobs 1
bash scripts/run.sh stage1 --memory awm --jobs 6 --judge-jobs 3 --memory-jobs 1
```

This adaptation of [Agent Workflow Memory](https://arxiv.org/abs/2409.07429)
uses the [Mind2Web online action prompts](agentmemorybench/memories/awm/upstream/SOURCE.md).
One buffer per stream collects all sessions and full-reward QA and execution
events in order. Every five eligible events trigger one memory model call at
temperature zero using the same prompt. It retains the original flight
example, permits facts needed for a reusable procedure and accepts NONE.
A QA event contains the question and agent prediction. Batches do not overlap.
Use a fresh output root for v4 if you have older AWM runs.

From the next event onward, QA and execution search all workflows in that
stream across domains. BGE-M3 embeds names and descriptions. The top eight
matches supply full steps subject to the shared 16,384-token injection cap.
Each workflow records its five source positions. Checkpoints retain pending
examples without flushing short batches at the end. The saved induction
output in `workflows/` allows embedding retries without repeating a successful
model call.

### B6 online XSkill

Protocol v12 filters Claude Code 2.1.143 skill reminders at the Messages
relay and grants Skill permissions only for names published by this stream.
Run `python -m scripts.checks.check_skill_catalog /path/to/claude` to verify
the installed CLI against a loopback mock before dispatch.
Only skills published by this stream before the event contribute their
instruction bodies to learning. External Skill calls and receipts stay in
the learning trace. The original agent-visible messages remain unchanged.
When the cluster agent reads a nonexistent skill, the tool lists the available
folders and explains how to create a skill and record an assignment.
The configured launcher defaults to `xskill-v12/` to keep previous checkpoints
separate. Reuse the original plans. Split allows 32 and cluster allows 20 tool requests or model calls
per agent run. Editing allows 64 of each so a full candidate batch leaves
room to write and commit. Once either limit is reached, the next completion
has no tools. Each stage
still validates its output. The promotion
threshold stays at 10 and each learning model response allows 4,096 tokens.
Claude Code and Docker keep their own budgets. During writes, status.md
shows the last completed learning call.
Each attempt saves timing, tokens, tool names and argument hashes under
`xskill/traj_*.calls.jsonl` without logging prompts or argument values.

The XSkill learning subprocess has a 1,800-second timeout per event attempt.
The XSkill section of `status.md` and stream totals in `summary.csv` report
split, cluster and edit calls, input plus output tokens, and elapsed seconds.
Edit time includes internal editor retries. Forced finals count tool-free
wrap-up requests. Reaching 4,096 output tokens and returning a length finish
are separate diagnostics. These totals cover committed updates, including
restored receipts. Inspect attempt logs for failures. Older receipts lack the
breakdown and cannot be used to infer zero costs.

Publications include revisions. Availability counts QA and execution targets
with at least one published skill before acting. Invocation and load target
counts deduplicate within each target. Raw invocation and load counts retain
repeated calls. Only calls to published XSkill names count. A load requires
both a successful tool result and a linked skill body. This does not establish
that the skill improved the answer.

Use the existing Claude Code installation and an isolated Python 3.13
environment. The check runs the upstream Agno agents with scripted provider
replies. Smoke and stage runs use the configured memory and judge services.

```bash
bash scripts/setup.sh xskill
bash scripts/run.sh check --memory xskill
bash scripts/run.sh smoke --memory xskill --jobs 1 --judge-jobs 1 --memory-jobs 1
```

Repeat the original command to resume.

Each stream starts with no skills. Claude Code discovers published skills in
its isolated workspace. XSkill prefers the native `.jsonl` beside each trace.
When it is missing, the update can recover from an intact `messages-v1`
capture ending in a final assistant response. The trajectory metadata records
this source. A rewritten history, unmatched tool result or missing Skill body
pauses the update. Resume reuses the saved answer and grade. Recovery leaves
the raw files untouched. Session events use the dated dialogue directly. The stream's
`xskill/` directory stores Markdown, metadata, update reports and alternating
snapshots. Preserve it alongside the checkpoints. A write counts a published
skill version. Candidate contributions are recorded in the update reports.
The [adapter notes](agentmemorybench/memories/xskill/SOURCE.md) describe
the publication rules and differences from the upstream watcher.

#### Inspect a converted trajectory

Convert a native Claude Code session locally without a model call. The
default online view groups skill text with tool output and renders the
initial question once. Use a separate output directory for each run.
Omit `--reward` for unscored events.

```bash
python -m scripts.convert_xskill tests/fixtures/xskill_sql.jsonl --output outputs/xskill-example --reward 1
```

### B7 online ACE

Run the [pinned upstream ACE roles](agentmemorybench/memories/ace/SOURCE.md)
in a dedicated Python 3.13 environment. Setup downloads the GitHub source
archive. To use a local copy set `AMB_ACE_ZIP` to the same revision's
GitHub ZIP. The check uses three synthetic events and normally six memory LLM requests.

```bash
bash scripts/setup.sh ace
bash scripts/run.sh check --memory ace
bash scripts/run.sh smoke --memory ace --jobs 1 --judge-jobs 1 --memory-jobs 1
```

Session, QA and execution each run Reflector and Curator in order.
In ACE v3 the Reflector receives each session transcript once, in the interaction
field. Curator retains the original context. Only fully injected bullets can receive helpful/harmful credit.
Sessions carry no such credit. Inspect `visible_ids` and `tags` in each
`playbook/*.reflection.json` to audit attribution. Curator sees the full book.
Use a fresh output directory for v3 if you have older ACE runs.
One playbook per stream is injected before QA and execution. No embedding
or reranker service is needed. The tokenizer enforces the common 16,384
token cap. Stage runs use B012 plans. B7 results live under
`online/fixed/b7`. Keep each stream's `playbook/` alongside its checkpoints.

### B8 ReMe

Protocol v3 removes AgentScope's standalone wall-clock reminder to keep
the event date authoritative and sends single text blocks as strings.
Replies with neither visible text nor tool calls trigger the normal retry
policy. Explicit text skips remain valid. The synthetic check prints HTTP
response field names, lengths and tool names without logging message bodies.


Use the [pinned ReMe engine](https://github.com/agentscope-ai/ReMe/tree/0f2f673494a5f601462ae470d065e9597e56e9d8).
Setup installs only the `reme` extra in a Python 3.13 environment with MCP 2.
The separate `claude` extra pins MCP 1 for the other baselines. Keep the existing
Claude Code binary and local BGE-M3 service. Set `--memory-jobs` to limit concurrent memory LLM requests.

```bash
bash scripts/setup.sh reme
bash scripts/run.sh check --memory reme
bash scripts/run.sh smoke --memory reme --jobs 1 --judge-jobs 1 --memory-jobs 1
```

Each stream owns one workspace. Auto Memory sees dated speaker turns or
an observer transcript with visible feedback, including failures. The
upstream history formatter drops structured tool results, so tool calls
and observations are serialized as text. ReMe uses the EverOS event clock.
Auto Dream runs after the final event of each LoCoMo session, including
the last session of a plan. No cron jobs or background file watchers run.
We synchronously index daily and digest notes before the next event.
Search uses BM25 and BGE-M3 with native link expansion and a limit of five.
Memory calls use the configured memory service with thinking disabled. Writes count
changed daily cards and created or updated digest nodes. Two alternating
workspace snapshots retain note modification times so Auto Dream can skip
unchanged sources after resumption. Use a fresh output root when changing memory models.

ReMe events expose `auto_memory_*` and `auto_dream_*` in the checkpoint
record's `cost` and in `events.jsonl`. Each phase reports `runs` (job starts),
`calls` (metered LLM replies), `tokens` (input plus output) and `elapsed_s`
(wall time inside the job, including waiting for a slot). The separate
index sync, snapshot and retry backoff are outside these timers. Successful
updates include metered attempts retried in the same process. A non-boundary
event has zero Dream runs. Missing provider usage stays unknown.

`daily_created`, `daily_updated`, `digest_created` and `digest_updated`
count committed changes. The phase counters break down existing totals,
so do not add them to memory LLM cost again. Inspect `cost.json` by kind,
`summary.csv` by stream and the ReMe table in `status.md` across streams.
Older checkpoints cannot supply this breakdown. Use a fresh output root
to obtain complete phase metrics.

### Adding a memory method

Register the bank factory, access mode and reproducibility settings in
[`memories/registry.py`](agentmemorybench/memories/registry.py). The batch
launcher and monitor use the same record for credentials and environment
selection. Each factory receives a fresh stream context. Keep the method's
LLM, prompts, storage and retrieval policy inside its adapter.

All banks implement `update`. Retrieval banks expose `search`, with the
shared injection limit applied in `memories/budget.py`. A native skill bank
exposes `skills_dir` instead and needs no retrieval tokenizer. See
[`tests/test_registry.py`](tests/test_registry.py) for an executable example.

The stream loop delegates individual events and retries to `execution/`.
`checkpoints.py` validates committed events, while `tracing/episode.py`
recovers graded episodes. The launcher selects the interpreter from the method registry.


### Inspect model and environment turns

Follow the `trace` path in an event to `traces/<task>-<index>-<timestamp>.json`
or `traces/qa/<position>-<timestamp>.json`. Each traced episode has its own
short-lived loopback relay between Claude Code and the configured Messages
endpoint. No shared service or extra launch command is required.

With `capture: messages-v1`, `initial` is the first Messages API request.
Inspect `initial.system`, `initial.tools` and `initial.messages` for the actual
system blocks, tool schemas, reminders, skill descriptions and recalled text.
The relay excludes HTTP headers, client metadata and message cache markers.
Treat traces as private because they contain conversations and tool results.

Each `turns` entry records one Messages request, with the returned assistant
`action`, HTTP status, stop reason and provider usage when available.
`response.messages` contains the input added before the next request,
including tool results and any native skill instructions. The last turn has
no next input. `replace_history` marks a rewritten transcript. The reader
applies option changes and history replacements automatically.

```bash
python -m scripts.show_prompt "$TRACE" --turn 1
python -m scripts.show_prompt "$TRACE" --turn 3
```

For reuse, iterate `agentmemorybench.tracing.messages.model_requests(trace)`.
An HTTP error or `capture_error` marks an incomplete sample. `cli-only`
means no Messages request was observed. Without `--turn`, the viewer also
supports earlier CLI prompts and reconstruction from B1/B2 checkpoints.

For executions, `worker.request` and `worker.turns` retain the original task
and Docker interactions for scoring, resumption and memory updates. These
can contain grading data. Never include them as model input. Use worker
steps for environment budgets and model turns for inference accounting.
For GRPO, collect token IDs, sampled-token masks and policy log probabilities
at rollout time in the inference backend.

A native skill bank supplies a stream-specific `skills_dir` and skips search.
QA and execution workspaces expose those skills under `.claude/skills`.
QA can answer directly or load one or more skills before answering.
Skill calls stay local to Claude Code and consume no worker steps.

### Freeze a schedule

Run `bash scripts/setup_judge.sh` once to install the pinned LoCoMo-Refined
public files and scorer. The planner queries the controller for available
sample IDs without starting an episode. Use the same manifest across methods.

```bash
python -m agentmemorybench.scenarios.mixed_stream --task db --history 6 --seed 1
python -m agentmemorybench.scenarios.mixed_stream --task ms-all --seed 1
```

- Choose `db`, `os`, `kg`, `alfworld`, `webshop` or `balanced-5` for the
  controlled comparison on histories 6 and 2. The balanced condition keeps
  a chosen domain's sample at its corresponding single-domain slot.
- Use `ms-all` without `--history` for ten independent streams. Each history
  gets one execution slot per QA, split as evenly as possible across five
  domains. Seeded rotation allocates remainders. Each domain cycles through
  shuffled IDs across users, with no repeats within one user.
- All 272 sessions retain dated dialogue text only. The text filter excludes
  521 multimodal questions and another six with missing or unresolved evidence.
  Each of the 855 remaining QA appears in the session of its last cited turn.
  The seed shuffles QA within that session and chooses the order inside each
  QA and execution pair. Use `--pairs 2` for a two-pair prefix.

### Replay a plan

Set the Claude Code gateway variables as above, then run one history at a time.

```bash
python -m agentmemorybench.runner \
    --manifest outputs/plans/db/seed-1/locomo-6/manifest.json \
    --model Qwen/Qwen3.8-27B --memory none --judge
```

Each session is a learning event. Each scored target opens a fresh Claude Code
workspace. Ordinary QA has no tools. Execution uses the worker's MCP
tools. With `--memory none` (B0), the fixed-access hooks run without storing
or retrieving any history. Search returns an empty list for each QA or live
worker request. Updates discard every session, prediction and trajectory,
regardless of feedback. The agent can still use tool results within its episode.
Every B0 event has `read_positions: []` and `written: false`.

The plan keeps references in a separate `questions.jsonl`. Each run records
`manifest.json`, `events.jsonl` with memory source positions and QA usage,
`predictions.jsonl`, and execution traces under `traces/`. Each prediction is
saved before grading. The runner appends each graded row to `scored.jsonl`
and records its true `llm_score` as the event's `reward`. QA `elapsed_s`
includes grading time, also reported separately as `judge_elapsed_s`.
The runner records the reward before moving to the next event.
A judge exception stops the stream and leaves completed
scores and the pending prediction on disk. When rescoring an interrupted run,
limit the questions file to answered IDs to avoid grading future questions as empty.

### Measure time and token use

Each completed event in `events.jsonl` has a `cost` object. After the stream
finishes, `cost.json` contains totals, per-target costs and a count, total and
mean for each event kind. The per-target denominator is QA plus execution
events, including ungraded targets. Session learning contributes to the
numerator. Use `by_kind.execution.mean.action_count` for mean execution steps.

- `wall_elapsed_s` covers the event loop including logging, after setup and the
  key prompt. Per-event `elapsed_s` includes grading. Use `elapsed_excl_judge_s`
  to remove it. `agent_elapsed_s` measures the CLI process including its tool
  calls. Search and update timings measure the memory hooks separately.
- `agent_tokens` adds regular input, cache reads, cache creation and output
  from a single complete source, in priority order of CLI `usage`, summed
  `modelUsage`, then captured Messages request usage. Events record
  `agent_usage_source`. Missing counts keep the full total unknown.
  `known_agent_tokens` sums fully measured targets. `agent_tokens_covered`
  and `agent_token_coverage` report their count and fraction across QA and
  execution. For older batches, run `python -m scripts.audit_tokens PATH_TO_SUITE`
  to print CSV for completed streams without rewriting checkpoints or scores.
  `inference_tokens` adds the memory LLM input and output to
  `agent_tokens`. These are token counts without price or cache discounts.
- Embedding tokens and online judge usage are separate. `judge_calls` counts
  returned completions, including multiple references. Exact matches can
  require zero completions. Offline rescoring leaves stream accounting unchanged.
- `search_calls` and `update_calls` count fixed-access hooks. B0 runs both hooks
  and reports zero writes. Memory methods receive a fresh `usage` keyword
  argument per hook. Call `usage.add_llm(input_tokens, output_tokens)` and
  `usage.add_embedding(tokens)` for each model response. Set
  `usage.actual_writes` during update if the store reports that count.
- Zero means no use. Missing measurements are `null`, including any aggregate
  that depends on a missing value. Pass `None` for unreported token counts.
  For opaque services, mark their unobservable counters as `None` explicitly.

For nonempty memory, install `python -m pip install -e '.[tokens]'` and pass
`--tokenizer /path/to/tokenizer.json` from the agent model. `injected_tokens`
counts the joined memory text once, excluding the prompt wrapper. It is
already included in agent input. Without a tokenizer, nonempty payloads have
unknown length. Empty payloads always count as zero, so B0 needs no tokenizer.

Compare completed runs with the same schedule, model, effort, timeout and judge
settings. Positive differences indicate higher usage than B0.

```bash
python -m agentmemorybench.evaluation.efficiency "$RUN" --baseline "$B0_RUN"
```

### Compare memory methods

Use the same history, seed, task, model and judge for paired comparisons.
The event log and stream totals report the same fields for B0 through B3.
The live Memory table in `status.md` uses pooled counts. The batch
`summary.csv` reports totals in seconds for each completed stream.

| Measure | Interpretation |
|---|---|
| Search ms | 1000 times `search_elapsed_s / search_calls`, including local reranking when used |
| Update ms excl. snapshot | 1000 times `update_excl_snapshot_s / update_calls`, including sessions and updates that retain nothing |
| Snapshot ms/update | 1000 times `snapshot_elapsed_s / update_calls` for the Mem0 ZIP and copy. Other methods store entries in the event checkpoint outside the timed hook |
| Calls | `memory_llm_calls`, `embedding_calls` and `rerank_calls` count returned service calls. An embedding batch counts once |
| Writes | StreamICL examples, Chunk-RAG chunks or Mem0 facts actually retained. The units differ across methods |

`update_elapsed_s` still includes the Mem0 snapshot. Excluding that snapshot
leaves API waiting, retries within the hook and database updates in the timing.
Older Mem0 runs cannot separate snapshot time and show unknown values.
Older B0 through B2 runs used no reranker. Their rerank usage is zero.
A zero denominator displays as a dash.

Execution traces now carry search metadata and counters. If interrupted
after grading but before the memory write, the runner reuses the ready
checkpoint or the saved terminal trace. Older traces without that metadata
still require a new lookup and have unknown original search latency.
The reports describe committed events. They cannot reconstruct all failed
requests, so use provider billing records for actual spend.

## Score LoCoMo predictions

Run from the repository root with the project virtual environment active.

```bash
bash scripts/setup_judge.sh
python -m scripts.check_judge
```

The setup script installs the unmodified [LoCoMo-Refined scorer at 8870911](https://github.com/mem-eval-suite/LoCoMo_refined/tree/887091190789e8d6760e70b9edd696539923dc4f)
under `.venv/locomo-refined` with its own license and notice. The check uses two
synthetic answers and expects a 1 for a paraphrase and a 0 for a wrong answer.
Both commands for scoring read `SILICONFLOW_API_KEY` or prompt without echo.
Requests to SiliconFlow's `Qwen/Qwen3-14B` may incur charges.

```bash
python -m agentmemorybench.evaluation.locomo \
    --questions questions.jsonl --predictions predictions.jsonl \
    --output outputs/scored.jsonl
```

Use matching `qa_id` values. The questions file contains `question` and `answer`
and the predictions file contains `predicted_answer`. Supply just the questions
in the evaluated stream. Missing predictions count as empty answers.

The file command uses the upstream CLI with its default concurrency of four
questions. The online runner calls the same pinned record scorer one QA at a
time and reuses the judge client. Both keep the default `refined` prompt,
temperature zero, thinking disabled with the upstream compatibility fallback,
normalization and scoring rules. The online runner manages retries at the
grading stage. File scoring keeps upstream retries. Exact matches and empty answers are
handled locally. Other requests contain the question, one reference and the
normalized prediction. Only evaluate text approved for the provider.
Use `llm_score` for QA accuracy. The scorer breaks ties across references using
F1 then BLEU and retains both scores. Keep references and scores out of agent memory.

## Use the client

```python
from agentmemorybench.environments import Controller

controller = Controller()
with controller.start_sample("dbbench-std", 0) as session:
    print(session.messages, session.tools)
    step = session.call_tool("execute_sql", query="SHOW TABLES")
    print(step.messages, step.finish, step.status, step.reward)
```

Each step sends one new assistant message. Use `session.step(message)` for plain-text answers. The context manager cancels unfinished samples on exit. A completed session is released by the controller.

To run the HTTP protocol tests locally, install the test extra and run pytest.

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

## Earlier work

[Benchmarking Continual Agent Memory for Online Learning, Transfer, and Forgetting](https://openreview.net/forum?id=MSXbrNExax) appeared at the Lifelong Agents Workshop at ICLR 2026.
