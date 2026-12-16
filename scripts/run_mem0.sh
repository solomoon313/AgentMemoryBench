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
export PATH="$PWD/.venv/node_modules/.bin:$PATH"
export ANTHROPIC_BASE_URL=http://127.0.0.1:18080 ANTHROPIC_API_KEY=local
export MEM0_TELEMETRY=False
export AMB_BGE_TOKENIZER=/opt/llm-serving/models/bge-m3/tokenizer.json
test -s "$AMB_BGE_TOKENIZER" || { echo "Start BGE-M3 first"; exit 1; }
root=/mnt/data/AgentMemoryBench/outputs/qwen38-27b/online/fixed
plans=()
case "$mode" in
    check) exec "$py" -m scripts.check_mem0 ;;
    smoke) ;;
    stage1|stage2)
        if [[ ! -s "$root/b3-dated/$mode/batch.json" ]]; then
            source_dir="$root/b012/$mode"
            test -s "$source_dir/batch.json" || { echo "Freeze B012 plans in $source_dir first"; exit 1; }
            plans=(--plans-from "$source_dir")
        fi ;;
    *) echo "Use setup, check, smoke, stage1 or stage2"; exit 2 ;;
esac
exec "$py" -u -m agentmemorybench.batch "$mode" --memory mem0 \
    --tokenizer /opt/llm-serving/models/Qwen3.8-27B/tokenizer.json \
    --output "$root/b3-dated" "${plans[@]}" "$@"
