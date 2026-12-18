# AgentMemoryBench

AgentMemoryBench studies how agents retain and use facts about a user and experience from earlier actions across a sequence of tasks.

This branch starts a new implementation. It reuses the Docker environments from the [previous code release](https://github.com/solomoon313/AgentMemoryBench/tree/9dfda8dede15bf16518524e4614ed89344795413). The new runner is under development.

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

### Running on DSW

Keep the Git checkout in `/mnt/workspace/AgentMemoryBench` and mount persistent storage at `/mnt/data`. This setup assumes Docker is enabled and the environment archives have already been prepared.

| Directory | Contents |
| --- | --- |
| `/mnt/workspace/AgentMemoryBench/` | Disposable checkout of the `rewrite` branch. Commit code changes on the development machine before deploying. |
| `/mnt/data/AgentMemoryBench/` | Deployed Compose file and scripts, image archives in `images/`, datasets in `data/`, Freebase in `assets/freebase/` and run traces in `outputs/`. |

If the workspace was cleared, restore the checkout with `git clone --branch rewrite --depth 1 https://github.com/solomoon313/AgentMemoryBench.git /mnt/workspace/AgentMemoryBench`. For an existing checkout, update it and run a probe with persistent output.

```bash
cd /mnt/workspace/AgentMemoryBench
git pull --ff-only
bash /mnt/data/AgentMemoryBench/start.sh
python3 -m agentmemorybench.environments.smoke db --output /mnt/data/AgentMemoryBench/outputs/smoke
```

The launcher skips KG when the Freebase archive is unavailable. Workers may take time to register after the containers start. Check `bash /mnt/data/AgentMemoryBench/status.sh` for the controller's worker list.

### Restore the DSW client after a restart

For the two-H20 environment with existing OSS assets, use
`bash scripts/restore_dsw.sh` or the copy packaged on persistent storage.
It requires the OSS prefix mounted at `/mnt/data`, the saved deployment
under `AgentMemoryBench/` and the independent `llm-serving/qwen38.sh`.
Run once per restart. The script starts local Qwen and BGE services in
the background, restores the Docker workers, and checks the client.
Logs are under `/mnt/workspace/amb-restore`. It never launches scored
experiments. A bundle and `locomo-refined.tar.gz` alongside the script
can restore the checkout and evaluator without GitHub. Python, npm and
inference dependencies may still need network access.

Once, from the checkout root, save the installer alongside your deployment scripts on the mounted storage.

```bash
cp -n scripts/setup_dsw.sh /mnt/data/AgentMemoryBench/setup_dsw.sh
```

After a restart, use the following commands with Git, Python 3.10+ with venv, Node.js and npm available.

```bash
bash /mnt/data/AgentMemoryBench/setup_dsw.sh &&
cd /mnt/workspace/AgentMemoryBench &&
source .venv/bin/activate
```

The installer clones `rewrite` if the checkout is missing. Existing checkouts stay at their current commit. It installs the Python dependencies and Claude Code 2.1.143 inside `.venv`. For subsequent shells just activate the environment. Installing requires network access. Start Docker workers separately with `bash /mnt/data/AgentMemoryBench/start.sh`.

If GitHub is unreachable from DSW, create a full bundle in a development checkout with `git bundle create AgentMemoryBench-rewrite.bundle refs/heads/rewrite`. Save it alongside the installer on persistent storage. The installer uses that snapshot for new checkouts and keeps GitHub as `origin` for future updates. For an existing checkout on `rewrite`, run `git pull --ff-only /mnt/data/AgentMemoryBench/AgentMemoryBench-rewrite.bundle rewrite`. The bundle covers Git history only. Python and npm packages still need a package registry or cache.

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
It stores the plan and run under `/mnt/data/AgentMemoryBench/outputs/check-stream`.
With `--judge`, the runner reads `SILICONFLOW_API_KEY` once before the first
event or prompts for it without echo. It grades each QA immediately after the
agent answers and waits for the score before running the next event. Omit
`--judge` for local inference only. Ungraded QA have no reward.
The smoke run checks the integration and does not enter the paper results.

### Run resumable B0 batches on DSW

Start with a small parallel check. The other two commands only freeze schedules.

```bash
bash scripts/run_b0.sh smoke --jobs 2
bash scripts/run_b0.sh stage1 --plan-only
bash scripts/run_b0.sh stage2 --plan-only
```

| Suite | Histories and tasks | Default seeds | Streams | QA + execution targets |
| --- | --- | --- | ---: | ---: |
| `smoke` | First two pairs of history 6 for each of DB and OS | 1 | 2 | 4 + 4 |
| `stage1` | Histories 6 and 2 paired separately with each of five domains | 1, 2, 3 | 30 | 2,985 + 2,985 |
| `stage2` | Histories 0–9, each with five domains mixed using balanced-5 | 1, 2, 3 | 30 | 2,565 + 2,565 |

The two stages use separate output directories. Stage 2 draws independently
for each history. Earlier `controlled` and `ms-all` suites remain available
for reproducing previous runs, with their original sampling rules.

Remove `--plan-only` to run a frozen suite with Qwen3.8-27B at medium effort.
The parent process reads `SILICONFLOW_API_KEY` or prompts once for the batch.
Each QA is graded immediately and may incur SiliconFlow charges. Up to
`--jobs` streams (default 2) run in separate processes. Each follows its own
event order. To test a subset, use e.g. `--seeds 1 --output /mnt/data/AgentMemoryBench/outputs/pilot`.

Use `--jobs 6 --judge-jobs 2` to run six streams with at most two simultaneous
online judge requests across this batch. Each reference answer uses a slot
only during the request. Local exact matches, agent calls and embeddings
consume no judge slots. The default is two. Both limits can change on resume.
Separate launchers have independent limits. This setting does not cap RPM or TPM.

The default root is `/mnt/data/AgentMemoryBench/outputs/b0-qwen38/<suite>/`.
Keep `batch.json`, `plans/`, `methods.json` and `protocol.json` together. The first launch
with scheduled work records the access mode and method settings, including
the retrieval tokenizer SHA-256, in `methods.json`. Planning alone does not
require a tokenizer. For a batch created before this file existed, the
launcher checks the method settings in existing stream manifests, including
completed streams, before creating the file. If they differ, restore the
original configuration or use a new output root. Rerun the same command to continue.
If the agent tokenizer moves, pass its new path with `--tokenizer`. Runs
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

An authentication or balance error from the shared SiliconFlow judge pauses
the entire batch immediately, without spending the five retries. The scheduler
stops launching streams and interrupts retry waits. Active streams can finish
their current episode or memory write. QA predictions are saved before grading.
Already-issued requests can still finish. The launcher reports the first
failure, stream, stage and saved progress, then exits nonzero after workers
stop. A generic 400 or 403, rate limit or network failure uses the normal
per-stage retry budget. If judge credentials need replacing, run
`unset SILICONFLOW_API_KEY` and repeat the same command with the same output
directory. Enter the authorized key at the hidden prompt. The pause only
applies to this invocation.

Repeat the command to continue all unfinished streams. To resume just one,
append the printed `--resume` option to the original command. For example,

```bash
bash scripts/run_retrieval.sh smoke --resume streamicl/db/seed-1/locomo-6
bash scripts/run_b0.sh smoke --resume db/seed-1/locomo-6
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

### Batch results

At batch end, `summary.csv` lists one row per stream. Only streams with
`cost.json` contribute measurements. Incomplete rows have blank metrics.
Resumed totals cover completed events and any reused answer, excluding
downtime and discarded attempts. For one standalone B0 stream, pass
`--resume-dir PATH` to `agentmemorybench.runner` to enable the same checkpoints.

### OS command input on DSW (1.2 to 1.3)

Pause the batch and run `bash scripts/upgrade_os.sh --stdin-eof` with the
1.2 worker and its saved task order. The OS tool accepts a complete script
with no channel for interactive replies. Version 1.3 gives each script EOF
on standard input, so commands such as `rm` on a write-protected file can
return a permission error without waiting for keyboard input. Explicit
pipes and redirections still work. Programs reading /dev/tty directly may
still time out. Record the worker version when comparing results.

The upgrade checks the frozen order and probes #25, #54 and #55 without
model calls. Run `bash scripts/upgrade_os.sh --stdin-eof rollback` to revert.

### OS user switching on DSW (1.1 to 1.2)

With the batch stopped and OS 1.1 installed, run `bash scripts/upgrade_os.sh --login`.
The N4 task (index 25 on the original DSW instance) ends its startup script
with `su - jack`. A login shell stays open, so the parent shell never emits
the completion marker. Version 1.2 runs the preparation separately, then
opens the persistent TTY as Jack. Task files and grading stay unchanged.
The upgrade pins the worker's file list using the previous group 4 row
sequence in `/mnt/data/AgentMemoryBench/recovery/os-order.txt` when available.
It checks every file and row against the reconstructed mapping, tests the user, directory,
file permissions and shell, then verifies sample 55. The previous deployment
files live in `before-os-1.2/`. Use `--login rollback` to revert to 1.1 or
`--login --reuse` to retry the switch after the 1.2 archive has been saved.
If the DSW recovery bundle is installed, the successful upgrade backs it
up and refreshes it from the local rewrite branch. Run
`bash /mnt/data/AgentMemoryBench/recovery/restore_dsw.sh --check` to check
the restored environment without relaunching services.

### OS sample 55 on DSW (1.0 to 1.1)

For new runs, stop the batch and run `bash scripts/upgrade_os.sh` from the
checkout. This builds `agentmemorybench/os:1.1` from local 1.0, fixes sample
55 and frames persistent Bash output with per-command markers. It keeps
1.0, saves a separate OS archive on OSS, updates the deployment scripts and
recreates only the OS worker. The verification opens sample 55 without
calling a model. Use `bash scripts/upgrade_os.sh rollback` to restore the
previous configuration. Reapply the standalone sample fix after rollback.
If verification failed after saving the archive, use `bash scripts/upgrade_os.sh --reuse`.
The check waits for the new worker HTTP endpoint and a refreshed controller
heartbeat before starting sample 55. Failure logs are in `before-os-1.1/`.
Keep 1.0 and 1.1 results separate. The Bash wrapper preserves directories
and variables but changes the value of `$?` seen across commands.

#### Legacy OS 1.0 only

On the original DSW image, sudo is absent and the package lists are empty.
The unconditional removal command in sample 55 exits with code 100 before
the worker emits a prompt. With the batch stopped and no active sessions,
run `python -m scripts.fix_os55` from the checkout. This backs up the task
file inside the OS worker, changes only that sample's setup to require an
absent sudo executable, and restarts only the OS worker. The task description
and evaluator are unchanged. The probe opens and cancels sample 55 without
asking the model for an answer. Repeat after recreating the worker from
the original image. Use the same fix for every baseline and seed.

### Compare StreamICL and Chunk-level RAG

With the Qwen service running, start one local [BGE-M3](https://huggingface.co/BAAI/bge-m3)
process for all streams. It loads the dense encoder directly with Transformers
in the existing `/opt/llm-serving/qwen38-cu129` Python environment. First launch
downloads the model files from ModelScope, checks their SHA-256 hashes and
caches them in `/mnt/data/models/bge-m3`. Later launches reuse the cache.

```bash
cp scripts/{bge_m3.sh,serve_bge.py} /mnt/data/llm-serving/
bash /mnt/data/llm-serving/bge_m3.sh serve cuda:0
```

Keep that terminal open. Use `cuda:1` or `cpu` to change the device. In a
second terminal, check the service and launch the benchmark from the checkout.
Fresh installs via `scripts/setup_dsw.sh` already include the client dependencies.

```bash
bash /mnt/data/llm-serving/bge_m3.sh check
source .venv/bin/activate
python -m pip install -e '.[retrieval]' -i https://mirrors.aliyun.com/pypi/simple/
bash scripts/run_retrieval.sh smoke --jobs 2
```

The default endpoint is `http://127.0.0.1:18081/v1/embeddings`. It returns
normalized CLS vectors and counts unpadded BGE tokens. Each input must fit
8192 BGE tokens. The Qwen3-14B judge still uses `SILICONFLOW_API_KEY`.
Opting into `--embedding-backend siliconflow` with a fresh `--output` also
sends retrieval queries and history to SiliconFlow, including dialogue and
potentially tool inputs and outputs. Use only approved data.
Use `--plan-only` for scheduling without embedding, agent or judge requests.

The first launch copies the matching B0 plans from
`/mnt/data/AgentMemoryBench/outputs/b0-qwen38/<suite>/` when available.
Otherwise it draws one shared set from the live worker IDs. Both methods use
the same questions, order and execution IDs, with independent memory per run.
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

Look in `/mnt/data/AgentMemoryBench/outputs/retrieval-qwen38-16k/<suite>/`.
`summary.csv` includes retrieved and injected lengths, embedding tokens,
index writes and the fraction of searches where the cap removed content.
In `runs/<method>/<domain>/seed-N/locomo-N/events.jsonl`, each retrieval
reports the source positions, similarity, zero-based chunk index (null for
whole events) and truncation. Multiple chunks can share a source position.
Each completed event checkpoints its new entries and vectors. Repeating the
command restores them without re-embedding old events. If an update fails
after scoring, the saved outcome is reused for that update.

To run a single method, pass `--memory streamicl` or `--memory chunk-rag`
and a fresh `--output` to the launcher. For the standalone runner, use
the same method names and supply `--tokenizer /path/to/tokenizer.json`.

### B3 personal memory with Mem0 OSS

Use the existing DSW Claude CLI, LoCoMo-Refined checkout, Qwen agent and
Transformers BGE-M3 service. Setup installs Mem0 in a separate Python
environment. It copies the standalone reranker launcher and server to OSS.
Check available GPU memory before starting the extra process. The server
accepts `cpu` instead of `cuda:1` if the GPUs are busy.

```bash
cd /mnt/workspace/AgentMemoryBench
bash scripts/run_mem0.sh setup
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
bash /mnt/data/llm-serving/bge_reranker.sh serve cuda:1
```

In a second terminal, run the local reranker check. The following Mem0
check sends one synthetic dialogue to SiliconFlow for extraction, reopens
the database and searches it. Smoke sends real benchmark events to the
same provider. The standalone check only requests the Mem0 key.
For batches, enter the Judge key first and the Mem0 key second at the
hidden prompts. The corresponding environment variables are
`SILICONFLOW_API_KEY` and `MEM0_SILICONFLOW_API_KEY`. Each configured
variable skips its own prompt. Mem0 never falls back to the Judge key.
On resume only pending Mem0 streams require the second key.

```bash
cd /mnt/workspace/AgentMemoryBench
bash /mnt/data/llm-serving/bge_reranker.sh check
bash scripts/run_mem0.sh check
bash scripts/run_mem0.sh smoke --jobs 1 --judge-jobs 1 --memory-jobs 1
```

The formal batches copy the existing B012 plans for each suite on first
launch. Freeze B012 for the corresponding suite first. B3 writes under
`/mnt/data/AgentMemoryBench/outputs/qwen38-27b/online/fixed/b3-dated`.

```bash
bash scripts/run_mem0.sh stage1 --jobs 6 --judge-jobs 3 --memory-jobs 2
bash scripts/run_mem0.sh stage2 --jobs 6 --judge-jobs 3 --memory-jobs 2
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
- Mem0 2.2.1 uses its native additive extraction prompt with Qwen/Qwen3-14B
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

### Compare Mem0 session formats on LoCoMo-6

Run `python -m scripts.compare_mem0_writes` with the Mem0 environment,
LoCoMo-Refined data and the local BGE-M3 service on port 18081. This
experiment sends the first public session to SiliconFlow for 195 successful
Qwen3-14B extractions. It does not use the agent, judge or reranker.

All variants set Observation Date from the session and store that same
date as metadata. D writes a single observer message. E sends the 37 named
turns in one request. F writes one turn per request in order. E and F use
James as user and John as assistant. Each method starts with an empty store
on each of five repeats. This probe leaves the main B3 protocol unchanged.

Rerun the same command to resume from `outputs/mem0-def`. Each step records
the extraction, prompt hash, time and usage. Each completed store has a
`result.json` with the verified facts, source positions and dates. Use a
fresh `--output` when changing inputs. Compare costs per session since F
makes 37 calls. Successful request time excludes rate-limit waits.

### B4 personal memory with EverOS OSS

Use the existing Claude CLI, LoCoMo-Refined checkout, Qwen agent, BGE-M3
and BGE reranker. EverOS requires Python 3.12 or newer. Setup uses uv
and a dedicated Python 3.13 environment. The BGE server must accept
OpenAI base64 requests. If an older server is running, replace its
serve_bge.py with the current script and restart it between experiments.

```bash
cd /mnt/workspace/AgentMemoryBench
bash scripts/run_everos.sh setup
bash scripts/run_everos.sh check
bash scripts/run_everos.sh smoke --jobs 1 --judge-jobs 1 --memory-jobs 1
```

The check writes two synthetic events and reopens their database. Both
commands use paid SiliconFlow extraction. Only the Profile task (including
regrouping) uses Qwen3.8-27B on local vLLM. Its optional
`EVEROS_PROFILE_VLLM_API_KEY` defaults to `local`. Set EVEROS_SILICONFLOW_API_KEY
or use the hidden prompt. The judge uses SILICONFLOW_API_KEY separately.
The launcher defaults to one in-flight memory LLM call across the batch.
This does not limit requests or tokens per minute.

Each stream embeds EverOS 1.8.0 in chat mode with a private local root.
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

Use `stage1` or `stage2` in place of `smoke` to reuse the corresponding
B012 plans. Outputs go under `/mnt/data/AgentMemoryBench/outputs/qwen38-27b/online/fixed/b4-local-profile`.
Keep the original `b4` runs separate. To test the new route on a saved QA
without modifying the run, use `python -m scripts.probe_everos_write RUN --event 71`.
This uses a temporary copy of the preceding rolling snapshot and calls both
providers. Run after the old batch exits and before its slots are overwritten.
Rerun the same command to resume.

### B5 online Agent Workflow Memory

Use the B012 environment and local BGE-M3. Supply the induction key at
the hidden prompt or via `AWM_SILICONFLOW_API_KEY`, separately from the
judge. The standalone check uses one paid induction request on five synthetic
SQL trajectories, then retrieves the result for a new query. The standard
smoke has only two executions per stream and tests the cold start.

```bash
bash scripts/run_awm.sh check
bash scripts/run_awm.sh smoke --jobs 1 --judge-jobs 1
bash scripts/run_awm.sh stage1 --jobs 6 --judge-jobs 3 --memory-jobs 1
```

Stage 1 and Stage 2 reuse the corresponding frozen B012 plans and write
under `online/fixed/b5`. Repeat the original command to resume the batch.

This adaptation of [Agent Workflow Memory](https://arxiv.org/abs/2409.07429)
uses the [Mind2Web online action prompts](agentmemorybench/memories/awm/upstream/SOURCE.md).
One buffer per stream collects all sessions and full-reward QA and execution
events in order. Every five eligible events trigger one Qwen3-14B call at
temperature zero using the same prompt. It retains the original flight
example, permits facts needed for a reusable procedure and accepts NONE.
A QA event contains the question and agent prediction. Batches do not overlap.
Use a fresh output root for v4 if you have older AWM runs.

To compare batch sizes 5 and 10, select a development stream with completed
events. Both arms use the same eligible prefix and never write to the run.
The first command only previews the cost in calls. The second sends the
events to SiliconFlow and prints JSONL with workflows and per-arm metrics.

```bash
python -m scripts.compare_awm "$DEV_RUN" --limit 20
python -m scripts.compare_awm "$DEV_RUN" --limit 20 --execute > awm-pilot.jsonl
```

Twenty eligible events require four plus two serial inductions. Compare
NONE rates, distinct workflows, first nonempty batch position (zero-based),
tokens and latency. Review the emitted workflows for reusable steps.
This pilot measures induction only. It does not measure downstream task scores.

From the next event onward, QA and execution search all workflows in that
stream across domains. BGE-M3 embeds names and descriptions. The top eight
matches supply full steps subject to the shared 16,384-token injection cap.
Each workflow records its five source positions. Checkpoints retain pending
examples without flushing short batches at the end. The saved induction
output in `workflows/` allows embedding retries without repeating a successful
model call.

### B6 online XSkill

Protocol v4 passes the thinking switch through vLLM chat template arguments.
It permits 20 tool calls per Agno learning agent run. The promotion
threshold stays at 10 and each learning model response allows 4,096 tokens.
Claude Code and Docker keep their own budgets. Use a new output root for v2
if you already started an eight-call XSkill batch.

Use the existing Claude Code installation and an isolated Python 3.13
environment. The check runs the upstream Agno agents with scripted provider
replies. Smoke and stage runs use the task model for learning and SiliconFlow for judging.

```bash
bash scripts/run_xskill.sh setup
bash scripts/run_xskill.sh check
bash scripts/run_xskill.sh smoke --jobs 1 --judge-jobs 1 --memory-jobs 1
```

Enter the SiliconFlow judge key separately. Press Enter at the XSkill prompt
for local vLLM, or set `XSKILL_VLLM_API_KEY`. Each `--memory-jobs` slot covers
one serial learning process. Stage runs reuse frozen B012 schedules.
B6 writes under `online/fixed/b6-local`. Repeat the original command to resume.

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

#### Input pilot

Convert a native Claude Code session locally without a model call. The
default online view groups skill text with tool output and renders the
initial question once. Use a separate output directory for each run.
Omit `--reward` for unscored events.

```bash
python -m scripts.convert_xskill tests/fixtures/xskill_sql.jsonl --output outputs/xskill-example --reward 1
```

The separate pilot below compares four learning views of one controlled SQL
session. It runs the upstream Agno split and clustering agents, not a benchmark
suite. See [source and protocol](agentmemorybench/memories/xskill/SOURCE.md).
Use a separate Python 3.13 environment and the local Qwen3.8-27B server.

```bash
uv venv --python 3.13 .venv-xskill
uv pip install --python .venv-xskill/bin/python -e '.[xskill-pilot]'
.venv-xskill/bin/python -m scripts.compare_xskill
```

### B7 online ACE

Run the [pinned upstream ACE roles](agentmemorybench/memories/ace/SOURCE.md)
in a dedicated Python 3.13 environment. Setup downloads the GitHub source
archive. To use a local copy set `AMB_ACE_ZIP` to the same revision's
GitHub ZIP. The check uses three synthetic events and normally six paid
Qwen3-14B requests. Supply the ACE key at the hidden prompt or through
`ACE_SILICONFLOW_API_KEY`. The judge retains its own key.

```bash
bash scripts/run_ace.sh setup
bash scripts/run_ace.sh check
bash scripts/run_ace.sh smoke --jobs 1 --judge-jobs 1 --memory-jobs 1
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
Use a fresh output root for v3 to avoid reusing earlier completed streams.

Use the [pinned ReMe engine](https://github.com/agentscope-ai/ReMe/tree/0f2f673494a5f601462ae470d065e9597e56e9d8).
Setup installs only the `reme` extra in a Python 3.13 environment with MCP 2.
The separate `claude` extra pins MCP 1 for the other baselines. Keep the existing
Claude Code binary and local BGE-M3 service. ReMe v5 uses the local task model
at `http://127.0.0.1:18080/v1`. Press Enter at the ReMe prompt for the local
placeholder or set `REME_VLLM_API_KEY`. The judge still requires its own
SiliconFlow key. Set `--memory-jobs` to limit concurrent memory LLM requests.

```bash
bash scripts/run_reme.sh setup
bash scripts/run_reme.sh check
bash scripts/run_reme.sh smoke --jobs 1 --judge-jobs 1 --memory-jobs 1
```

Each stream owns one workspace. Auto Memory sees dated speaker turns or
an observer transcript with visible feedback, including failures. The
upstream history formatter drops structured tool results, so tool calls
and observations are serialized as text. ReMe uses the EverOS event clock.
Auto Dream runs after the final event of each LoCoMo session, including
the last session of a plan. No cron jobs or background file watchers run.
We synchronously index daily and digest notes before the next event.
Search uses BM25 and BGE-M3 with native link expansion and a limit of five.
Memory calls follow the agent `--model` and request disabled thinking. Writes count
changed daily cards and created or updated digest nodes. Two alternating
workspace snapshots retain note modification times so Auto Dream can skip
unchanged sources after resumption. Stage runs reuse B012 plans and
write to `online/fixed/b8-local-v5`. This keeps v5 results separate from
older runs where vLLM could ignore the top-level thinking switch. Only local
learning requests set `chat_template_kwargs.enable_thinking=false`.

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
recovers graded episodes. DSW launchers share `scripts/common.sh` and
retain their method-specific setup commands.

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
