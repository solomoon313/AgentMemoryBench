#!/usr/bin/env bash
# Personal memory runs in each stream worker, with its own local EverOS root.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?use setup, check, smoke, stage1 or stage2}
shift
py=.venv-everos/bin/python
if [[ $mode == setup ]]; then
    uv=${AMB_UV:-/opt/llm-serving/qwen38-cu129/bin/uv}
    [[ -x $uv ]] || uv=uv
    [[ -x $py ]] || "$uv" venv --python 3.13 .venv-everos
    "$uv" pip install --python "$py" -e '.[claude,everos]' -i https://mirrors.aliyun.com/pypi/simple/ ||
        "$uv" pip install --python "$py" -e '.[claude,everos]' -i https://pypi.org/simple
    "$uv" pip check --python "$py"
    exit
fi
export PATH="$PWD/.venv/node_modules/.bin:$PATH"
export ANTHROPIC_BASE_URL=http://127.0.0.1:18080 ANTHROPIC_API_KEY=local
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
export no_proxy=$NO_PROXY
root=/mnt/data/AgentMemoryBench/outputs/qwen38-27b/online/fixed
plans=()
case "$mode" in
    check) exec "$py" -m scripts.check_everos_memory ;;
    smoke) ;;
    stage1|stage2)
        if [[ ! -s "$root/b4/$mode/batch.json" ]]; then
            source_dir="$root/b012/$mode"
            test -s "$source_dir/batch.json" || { echo "Freeze B012 plans in $source_dir first"; exit 1; }
            plans=(--plans-from "$source_dir")
        fi ;;
    *) echo "Use setup, check, smoke, stage1 or stage2"; exit 2 ;;
esac
exec "$py" -u -m agentmemorybench.batch "$mode" --memory everos --memory-jobs 1 \
    --tokenizer /opt/llm-serving/models/Qwen3.8-27B/tokenizer.json \
    --output "$root/b4" "${plans[@]}" "$@"
