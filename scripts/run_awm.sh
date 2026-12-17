#!/usr/bin/env bash
# Reuse the B012 environment, local BGE-M3 and the pinned LoCoMo judge.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?use check, smoke, stage1 or stage2}
shift
py=.venv/bin/python
source scripts/common.sh
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
export no_proxy=$NO_PROXY
if [[ $mode == check ]]; then exec "$py" -m scripts.check_awm; fi
run_matched_batch awm b5 --memory-jobs 1 "$@"
