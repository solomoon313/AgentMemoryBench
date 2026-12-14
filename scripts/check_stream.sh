#!/usr/bin/env bash
# Run from the DSW checkout after setup_dsw.sh and setup_judge.sh.
set -euo pipefail
source .venv/bin/activate
export PATH="$PWD/.venv/node_modules/.bin:$PATH"
export ANTHROPIC_BASE_URL=http://127.0.0.1:18080
export ANTHROPIC_API_KEY=local
out=/mnt/data/AgentMemoryBench/outputs/check-stream

# Earlier setup_judge.sh releases downloaded this archive but only extracted the scorer.
dest=.venv/locomo-refined
if [[ ! -f "$dest/data/public/questions.jsonl" ]]; then
    tar -xzf "$dest/upstream.tar.gz" --strip-components=1 -C "$dest" --wildcards '*/data/public/*.jsonl'
fi

python -m agentmemorybench.scenarios.mixed_stream \
    --task db --history 6 --seed 1 --pairs 2 --output "$out/plans"
python -m agentmemorybench.runner \
    --manifest "$out/plans/db/seed-1/locomo-6/smoke-2/manifest.json" \
    --model Qwen/Qwen3.8-27B --memory recent --output "$out/runs" "$@"
