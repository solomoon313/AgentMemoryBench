# E9 Transfer

Each unseen target has one to three source IDs. A stream is eligible only if it contains every ID. The first probe uses the first E8 snapshot whose completed prefix contains the last source. Probe again at each later snapshot, regardless of earlier scores. This measures opportunity to use experience. It does not establish that a particular trace caused success.

## DSW A

See [E9.4](E94.md) for concurrent runs. The repository includes adapters only. Install targets.jsonl, sources.json and accepted.json from the matching private E9.4 bundle in data/transfer. Keep the original target file intact. The frozen selection contains 547 tasks and yields 3,025 probes per full method. The dataset contains gold evidence and answers and must remain outside Git. Configure AMB_JUDGE_URL and AMB_MEMORY_URL for remote services. Otherwise configs/services.toml applies.

Use a separate unpacked code directory. The launcher links existing virtual environments without installing packages. The six frozen plans must be available on persistent storage. Keep evidence, prompts, trajectories, reviews, credentials and service logs private.

```bash
cd /mnt/workspace/AgentMemoryBench
bash scripts/e9.sh check
bash scripts/e9.sh plan none --environment db
bash scripts/e9.sh plan oracle
bash scripts/e9.sh verify --only db kg alfworld webshop --limit 1
bash scripts/e9.sh verify --only db kg alfworld webshop
E9_OUT=/mnt/data/AgentMemoryBench/outputs/qwen38-27b/transfer/e9-os-v2 bash scripts/e9.sh verify --only os
```

Check verifies package hashes if present and prints the local image inventory. Plan checks inputs and five saved boundaries per stream. Both run without inference. The verification script runs reference and contrast checks on separate disposable environments. The default image tags are mysql:8, python:3.11-slim, agentmemorybench/alfworld:1.0, agentmemorybench/webshop:1.0 and agentmemorybench/kg:1.0. It never pulls images. To use locally installed variants, export E9_DB_IMAGE, E9_OS_IMAGE, E9_ALFWORLD_IMAGE, E9_WEBSHOP_IMAGE or E9_KG_IMAGE before verification and evaluation. KG uses E9_KG_NETWORK (agentmemorybench_default) to reach the existing Freebase service. Other environments have no container network. Do not restart or reconfigure any active workers.

Each adapter resets between probes. DB and OS use separate containers for each episode. ALFWorld, WebShop and KG reuse an isolated interpreter per domain, creating a fresh episode each time. WebShop verification covers all three seed variants. To isolate failed preflight checks use `bash scripts/e9.sh verify --only db kg --retry-errors`. Keep the first audit separately before retrying. Read the per-target JSON evidence. A failed control or missing proof blocks the affected evaluation. When changing data or adapters, use a new version and output directory. Never silently exclude failed targets from a reported result.

## Inference

Only run after checking service health and available space. Use an interactive terminal for hidden credential prompts. Alternatively provide AMB_JUDGE_API_KEY and AMB_MEMORY_API_KEY through the existing secure environment. Set E9_BASE to the Qwen experiment root, E9_SOURCE to override an individual stage2 suite, E9_DATA for the candidate directory, or E9_OUT for a new version. Default reports are under the experiment root at transfer/e9/runs/METHOD/SCOPE. Avoid concurrent writers to the same output.

```bash
bash scripts/e9.sh run oracle --limit 1
bash scripts/e9.sh run none --environment locomo --limit 1
E9_OUT=${E9_BASE:-/mnt/data/AgentMemoryBench/outputs/qwen38-27b}/transfer/e9-os-v2 bash scripts/e9.sh run none --environment os --limit 1
bash scripts/e9.sh run oracle
bash scripts/e9.sh run none --environment locomo
bash scripts/e9.sh run recent-context --environment locomo
bash scripts/e9.sh report recent-context --environment locomo
```

Use the same command without the limit to resume a scope. Run each environment separately. Methods are none, oracle, streamicl, chunk-rag, recent-context, mem0, everos, awm, xskill, ace and reme. Oracle uses the no-memory run only for schedule and harness settings. It supplies timestamped dialogue evidence to the QA agent, with no reference answers. For other methods the original retrieval policy, budget, published skill visibility and snapshot digest checks remain in effect. The transfer path never calls memory update. The existing E8 run remains read only.

Use `status.md` for saved probes and estimated remaining time. Rerun after addressing a pause. Each JSON result has a trace path relative to its snapshot folder. Previously completed results are skipped only within the same frozen plan. Report-only rebuilds summaries without model calls. Do not run report-only concurrently with a writer. The indices and summaries include partial rewards, binary success, efficiency counters and seed-level aggregates. A missing variance means fewer than two observed seeds. Aggregate first over targets within a stream and then equally over histories within a seed. Report sample variance over seeds. Counts can change at successive checkpoints. The paired changes compare exactly the same target and stream across two marks.

```bash
r=/mnt/data/AgentMemoryBench/outputs/qwen38-27b/transfer/e9/runs
bash scripts/e9.sh compare "$r/recent-context/locomo" "$r/oracle/locomo" "$r/qa-delta.json"
bash scripts/e9.sh compare "$r/recent-context/locomo" "$r/none/locomo" "$r/none-delta.json"
```

Positive differences mean higher success for the first method. Report QA against oracle and execution against none. Use no-memory QA as a shortcut diagnostic. Reference trajectories, negative controls, oracle results and human reviews measure different properties. Do not equate a successful build with a validated transfer effect.
