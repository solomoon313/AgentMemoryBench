#!/usr/bin/env bash
# From a DSW checkout with setup_dsw.sh and setup_judge.sh already run.
set -euo pipefail
source .venv/bin/activate
source scripts/common.sh
exec python -u -m agentmemorybench.batch --output /mnt/data/AgentMemoryBench/outputs/b0-qwen38 "$@"
