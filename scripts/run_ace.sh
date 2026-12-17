#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?use setup, check, smoke, stage1 or stage2}
shift
py=.venv-ace/bin/python
if [[ $mode == setup ]]; then
    uv=${AMB_UV:-/opt/llm-serving/qwen38-cu129/bin/uv}
    [[ -x $uv ]] || uv=uv
    [[ -x $py ]] || "$uv" venv --python 3.13 .venv-ace
    "$uv" pip install --python "$py" -e '.[claude,ace]' -i https://mirrors.aliyun.com/pypi/simple/ ||
        "$uv" pip install --python "$py" -e '.[claude,ace]' -i https://pypi.org/simple
    "$uv" pip check --python "$py"
    exec "$py" -m scripts.setup_ace
fi
source scripts/common.sh
if [[ $mode == check ]]; then exec "$py" -m scripts.check_ace; fi
run_matched_batch ace b7 --memory-jobs 1 "$@"
