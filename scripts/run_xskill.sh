#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:?use setup, check, smoke, stage1 or stage2}
shift
py=.venv-xskill/bin/python
if [[ $mode == setup ]]; then
    uv=${AMB_UV:-/opt/llm-serving/qwen38-cu129/bin/uv}
    [[ -x $uv ]] || uv=uv
    [[ -x $py ]] || "$uv" venv --python 3.13 .venv-xskill
    "$uv" pip install --python "$py" -e '.[xskill]' -i https://mirrors.aliyun.com/pypi/simple/ ||
        "$uv" pip install --python "$py" -e '.[xskill]' -i https://pypi.org/simple
    exec "$uv" pip check --python "$py"
fi
source scripts/common.sh
if [[ $mode == check ]]; then
    "$py" -c "import xskill, agno"
    exec "$py" -m pytest -q tests/test_xskill_trajectory.py tests/test_xskill_online.py
fi
run_matched_batch xskill b6 --memory-jobs 1 "$@"
