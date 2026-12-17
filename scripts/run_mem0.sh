#!/usr/bin/env bash
# B3 uses a separate Python environment. Reuse the existing CLI and judge source.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?use setup, check, smoke, stage1 or stage2}
shift
py=.venv-mem0/bin/python
if [[ $mode == setup ]]; then
    [[ -x $py ]] || python3 -m venv .venv-mem0
    "$py" -m pip install -e '.[claude,mem0]' --retries 1 -i https://mirrors.aliyun.com/pypi/simple/ ||
        "$py" -m pip install -e '.[claude,mem0]' -i https://pypi.org/simple
    "$py" -m pip check
    mkdir -p /mnt/data/llm-serving
    cp scripts/{bge_reranker.sh,serve_reranker.py} /mnt/data/llm-serving/
    exit
fi
source scripts/common.sh
export MEM0_TELEMETRY=False
export AMB_BGE_TOKENIZER=/opt/llm-serving/models/bge-m3/tokenizer.json
test -s "$AMB_BGE_TOKENIZER" || { echo "Start BGE-M3 first"; exit 1; }
if [[ $mode == check ]]; then exec "$py" -m scripts.check_mem0; fi
run_matched_batch mem0 b3-dated "$@"
