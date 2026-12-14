#!/usr/bin/env bash
# From a DSW checkout with setup_dsw.sh and setup_judge.sh already run.
set -euo pipefail
source .venv/bin/activate
export PATH="$PWD/.venv/node_modules/.bin:$PATH"
export ANTHROPIC_BASE_URL=http://127.0.0.1:18080
export ANTHROPIC_API_KEY=local
exec python -u -m agentmemorybench.batch --output /mnt/data/AgentMemoryBench/outputs/b0-qwen38 "$@"
