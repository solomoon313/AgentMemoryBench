#!/usr/bin/env bash
# Run both retrieval baselines against one set of frozen plans.
set -euo pipefail
suite="$1"
shift
source .venv/bin/activate
source scripts/common.sh
out=/mnt/data/AgentMemoryBench/outputs
source_plan=()
if [[ -f "$out/b0-qwen38/$suite/batch.json" ]]; then
    source_plan=(--plans-from "$out/b0-qwen38/$suite")
fi
if [[ ! -f "$tokenizer" ]]; then
    tokenizer=/mnt/data/models/Qwen3.8-27B/tokenizer.json
fi
exec python -u -m agentmemorybench.batch "$suite" \
    --output "$out/retrieval-qwen38-16k" --memory streamicl chunk-rag \
    --tokenizer "$tokenizer" "${source_plan[@]}" "$@"
