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
source scripts/common.sh
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
export no_proxy=$NO_PROXY
if [[ $mode == check ]]; then exec "$py" -m scripts.check_everos_memory; fi
run_matched_batch everos b4-local-profile --memory-jobs 1 "$@"
